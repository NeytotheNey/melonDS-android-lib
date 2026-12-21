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

#include "GPU3D_OpenGL.h"

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include "NDS.h"
#include "GPU.h"
#include "GPU3D_OpenGL_shaders.h"
#include "GPU3D_ComputeStats.h"
#include "Platform.h"
#include "WideMelon.h"

namespace melonDS
{

// Debug only: GLTIME passes and SCENEFRAGS counters; nothing while their switches are off.
#ifdef MELONADE_DEBUG_TOOLS
#define GL_TIMER(pass) do { if (Timers) Timers->Begin(GLPass::pass); } while (0)
#define GL_TIMER_END() do { if (Timers) Timers->End(); } while (0)
#define FRAG_PASS(pass) do { if (FragCounter) SetFragPass(GLFragCounter::Frag_##pass); } while (0)
#define TRANS_SKIPPED(field) do { if (TransStats) TransStats->Sec.field++; } while (0)
#else
#define GL_TIMER(pass) do {} while (0)
#define GL_TIMER_END() do {} while (0)
#define FRAG_PASS(pass) do {} while (0)
#define TRANS_SKIPPED(field) do {} while (0)
#endif

// GPU::GLPace's clock
static s64 PaceNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool GLRenderer::BuildRenderShader(bool wbuffer, bool fragCount, bool fetch, bool nodiscard, bool full, int edge)
{
    char shadername[80];
    char probename[16] = "";
    if (TexProbe)
        snprintf(probename, sizeof(probename), "TexProbe%d", TexProbe);
    // GPU::GLTexCache 256: the color-only build is only the cache-only programs', never the twins'
    bool colorOnly = TexCache && TexColorPlane && TexColorOnly && TexCacheOnly && !full;
    snprintf(shadername, sizeof(shadername), "RenderShader%c%s%s%s%s%s%s%s%s", wbuffer?'W':'Z', fetch ? "Fetch" : "",
        nodiscard ? "NoDiscard" : "", fragCount ? "Count" : "", probename,
        TexCache ? (TexCacheOnly && !full ? "TexCacheOnly" : "TexCache") : "", TexCache && TexWrapVS ? "WrapVS" : "",
        TexCache && TexColorPlane ? (colorOnly ? "ColorOnly" : "Color") : "", edge == 2 ? "EdgeLines" : edge ? "Edge" : "");

    // kShaderHeader has no newline of its own, the common sources start with one
    const char* wbufdef = wbuffer ? "\n#define WBuffer" : "";
    // GLTexCache 64: per-polygon wrap constants come from the vertex shader in a flat varying.
    const char* wrapdef = TexCache && TexWrapVS ? "\n#define TexWrapVS" : "";
    // GLEdgeMark 1: opaque fragments set the edge flag from their polygon outline; GLEdgeFast bit 1 passes up to 4 edges flat.
    const char* edgedef = edge == 2 ? "\n#define EdgeMark\n#define EdgeLines" : edge ? "\n#define EdgeMark" : "";

    std::string vsbuf;
    vsbuf += kShaderHeader;
    vsbuf += wbufdef;
    vsbuf += wrapdef;
    vsbuf += edgedef;
    vsbuf += kRenderVSCommon;
    vsbuf += kRenderVS;

    std::string fsbuf;
    fsbuf += kShaderHeader;
    // GPU::GLTransSkip bit 2: only built when the extension is listed (PrepareFetchShaders)
    if (fetch)
        fsbuf += "\n#extension GL_EXT_shader_framebuffer_fetch : require\n#define FramebufferFetch";
    // GPU::GLNoDiscard: kRenderFS's opaque-only main, without discard
    if (nodiscard)
        fsbuf += "\n#define NoDiscard";
    // GLTexProbe (renders wrong): the texture lookups become one fetch, none, wrap and one, or wrap and two.
    if (TexProbe == 1)
        fsbuf += "\n#define TexProbeFetch";
    else if (TexProbe == 2)
        fsbuf += "\n#define TexProbeConst";
    else if (TexProbe == 3)
        fsbuf += "\n#define TexProbeWrap";
    else if (TexProbe == 4)
        fsbuf += "\n#define TexProbeChain";
    // GLTexCache: the nearest lookup reads the decoded texel heap; never together with the probe.
    if (TexCache)
        fsbuf += "\n#define TexCache";
    // GLTexCache: the nearest lookup without the old decode path, except in the twins.
    if (TexCache && TexCacheOnly && !full)
        fsbuf += "\n#define TexCacheOnly";
    // GLTexCache 128 (measurement only) reads the color plane; 256 (debug) drops the record path.
    if (TexCache && TexColorPlane)
        fsbuf += "\n#define TexColorPlane";
    if (colorOnly)
        fsbuf += "\n#define TexColorOnly";
    fsbuf += wrapdef;
#ifdef MELONADE_DEBUG_TOOLS
    // debug only, GPU::GLEdgeFast 4: the EdgeLines builds fail, to test the fallback to the texture ones
    if (edge == 2 && FailEdgeLines)
        fsbuf += "\n#error gledgefast 4 makes the EdgeLines programs fail on purpose";
    // debug only, GPU::GLTexCache 32: a twin that can't build, to test TexCacheOff
    if (full && FailTwins)
        fsbuf += "\n#error gltexcache 32 makes the twins fail on purpose";
#endif
    fsbuf += wbufdef;
    fsbuf += edgedef;
    fsbuf += kRenderFSCommon;
#ifdef MELONADE_DEBUG_TOOLS
    if (fragCount)
    {
        // debug only: the counter declarations, and the count first thing in main
        fsbuf += kRenderFSFragCount;
        std::string fs = kRenderFS;
        // kRenderFS's first main is the NoDiscard build's, which counting builds skip; the normal one follows under #else.
        size_t mainPos = fs.rfind("void main()");
        size_t brace = mainPos == std::string::npos ? std::string::npos : fs.find('{', mainPos);
        if (brace == std::string::npos)
            return false;
        fs.insert(brace + 1, kRenderFSFragCountHit);
        fsbuf += fs;
    }
    else
#endif
    fsbuf += kRenderFS;

    GLuint prog;
    bool ret = OpenGL::CompileVertexFragmentProgram(prog,
        vsbuf, fsbuf,
        shadername,
        {{"vPosition", 0}, {"vColor", 1}, {"vTexcoord", 2}, {"vPolygonAttr", 3}, {"vEdgeInfo", 4},
         {"vEdgeLine0", 5}, {"vEdgeLine1", 6}, {"vEdgeLine2", 7}},
        {{"oColor", 0}, {"oAttr", 1}});

    if (!ret) return false;

    GLint uni_id = glGetUniformBlockIndex(prog, "uConfig");
    glUniformBlockBinding(prog, uni_id, 0);

    glUseProgram(prog);

    uni_id = glGetUniformLocation(prog, "TexMem");
    glUniform1i(uni_id, 0);
    uni_id = glGetUniformLocation(prog, "TexPalMem");
    glUniform1i(uni_id, 1);
    if (TexCache)
    {
        glUniform1i(glGetUniformLocation(prog, "TexHeap"), 2);
        glUniform1i(glGetUniformLocation(prog, "TexPalLinear"), 3);
        if (TexColorPlane)
            glUniform1i(glGetUniformLocation(prog, "TexColor"), 4);
    }
    if (edge)
        glUniform1i(glGetUniformLocation(prog, "EdgeTex"), 5);

    int id = (nodiscard ? 4 : (int)wbuffer + (fetch ? 2 : 0)) + (full ? FullShader : 0) + (edge == 2 ? EdgeLineShader : edge ? EdgeShader : 0);
    DepthBiasLoc[id] = glGetUniformLocation(prog, "uDepthBias");
    glUniform1f(DepthBiasLoc[id], 0.0f);
    DepthBias[id] = 0.0f;

    RenderShader[id] = prog;
    RenderModeULoc[id] = glGetUniformLocation(prog, "uRenderMode");
#ifdef MELONADE_DEBUG_TOOLS
    FragPassLoc[id] = fragCount ? glGetUniformLocation(prog, "uFragPass") : -1;
#endif

    return true;
}

// GLTransSkip bit 2: RenderShader[2] and [3] build on first use; false without the extension or on failure.
bool GLRenderer::PrepareFetchShaders()
{
    if (!HasFramebufferFetch)
        return false;
    if (RenderShader[2] && RenderShader[3])
        return true;
    if (FetchShadersTried)
        return false;
    FetchShadersTried = true;

    bool fragCount = false;
#ifdef MELONADE_DEBUG_TOOLS
    fragCount = FragCounter != nullptr;
#endif
    if (!BuildRenderShader(false, fragCount, true) || !BuildRenderShader(true, fragCount, true))
    {
        glDeleteProgram(RenderShader[2]);
        glDeleteProgram(RenderShader[3]);
        RenderShader[2] = RenderShader[3] = 0;
        Platform::Log(Platform::LogLevel::Warn, "GLTRANS: the framebuffer fetch programs didn't build, gltrans 4 stays off\n");
        CurShaderID = -1;
        return false;
    }

    // BuildRenderShader leaves its program in use
    CurShaderID = -1;
    CurRenderMode = -1;
    return true;
}

// GLNoDiscard: RenderShader[4] builds on first use; false on failure and the frame draws as with the switch off.
bool GLRenderer::PrepareNoDiscardShader()
{
    if (RenderShader[4])
        return true;
    if (NoDiscardTried)
        return false;
    NoDiscardTried = true;

    if (!BuildRenderShader(false, false, false, true))
    {
        glDeleteProgram(RenderShader[4]);
        RenderShader[4] = 0;
        Platform::Log(Platform::LogLevel::Warn, "GLNODISCARD: the no-discard program didn't build, glnodiscard stays off\n");
        CurShaderID = -1;
        return false;
    }

    // BuildRenderShader leaves its program in use
    CurShaderID = -1;
    CurRenderMode = -1;
    return true;
}

// GLTexProbe and GLTexCache: rebuild RenderShader[0] and [1] with the variant, and fall back if they fail.
void GLRenderer::SetRenderVariant(int probe, bool cache, bool only, bool wrapvs, bool color, bool colorOnly)
{
    only = cache && only;
    wrapvs = cache && wrapvs;
    color = cache && color;
    colorOnly = color && only && colorOnly;
    if (probe == TexProbe && cache == TexCache && only == TexCacheOnly && wrapvs == TexWrapVS
        && color == TexColorPlane && colorOnly == TexColorOnly)
        return;

    bool fragCount = false;
#ifdef MELONADE_DEBUG_TOOLS
    fragCount = FragCounter != nullptr;
#endif
    int oldProbe = TexProbe;
    bool oldCache = TexCache, oldOnly = TexCacheOnly, oldWrapVS = TexWrapVS;
    bool oldColor = TexColorPlane, oldColorOnly = TexColorOnly;
    GLuint prev[2] = { RenderShader[0], RenderShader[1] };
    TexProbe = probe;
    TexCache = cache;
    TexCacheOnly = only;
    TexWrapVS = wrapvs;
    TexColorPlane = color;
    TexColorOnly = colorOnly;
    bool cacheVariantChanged = cache != oldCache || only != oldOnly || wrapvs != oldWrapVS
        || color != oldColor || colorOnly != oldColorOnly;
    bool built0 = BuildRenderShader(false, fragCount);
    bool built1 = built0 && BuildRenderShader(true, fragCount);
    if (!built1)
    {
        if (built0)
            glDeleteProgram(RenderShader[0]);
        if (probe != oldProbe)
            Platform::Log(Platform::LogLevel::Warn, "GLTEXPROBE: the probe %d render programs didn't build, gltexprobe stays at %d\n", probe, oldProbe);
        if (cacheVariantChanged)
            Platform::Log(Platform::LogLevel::Warn, "GLTEXCACHE: the render programs %s the texel heap lookup%s%s%s didn't build, gltexcache stays %s\n",
                cache ? "with" : "without", only ? " only" : "", wrapvs ? " and the vertex shader wrap" : "",
                color ? (colorOnly ? " and the color plane only" : " and the color plane") : "", oldCache ? "on" : "off");
        TexProbe = oldProbe;
        TexCache = oldCache;
        TexCacheOnly = oldOnly;
        TexWrapVS = oldWrapVS;
        TexColorPlane = oldColor;
        TexColorOnly = oldColorOnly;
        BuildRenderShader(false, fragCount);
        BuildRenderShader(true, fragCount);
    }
    for (int i = 0; i < 2; i++)
        if (RenderShader[i] != prev[i])
            glDeleteProgram(prev[i]);

    glDeleteProgram(RenderShader[2]);
    glDeleteProgram(RenderShader[3]);
    glDeleteProgram(RenderShader[4]);
    RenderShader[2] = RenderShader[3] = RenderShader[4] = 0;
#ifdef MELONADE_DEBUG_TOOLS
    FragPassLoc[2] = FragPassLoc[3] = FragPassLoc[4] = -1;
#endif
    DropFullShaders();
    DropEdgeShaders();
    FetchShadersTried = false;
    NoDiscardTried = false;
    CurShaderID = -1;
    CurRenderMode = -1;
    if (built1 && probe != oldProbe)
        Platform::Log(Platform::LogLevel::Info, "GLTEXPROBE: render programs built with texture probe %d (renders wrong on purpose)\n", TexProbe);
    if (built1 && cacheVariantChanged)
        Platform::Log(Platform::LogLevel::Info, "GLTEXCACHE: render programs built %s the texel heap lookup%s%s%s\n", TexCache ? "with" : "without",
            TexCacheOnly ? " only (step 2, the old decode path is in twins made when a polygon needs it)" : "",
            TexWrapVS ? ", its wrap constants made in the vertex shader (step 3)" : "",
            TexColorPlane ? (TexColorOnly ? ", the color plane only, no record path (step 4, 256)"
                                          : ", the color plane (step 4, palette-tracked)") : "");
}

// The probe wins over the heap lookup; any GLTexCache change restarts the heap, which exists only with the lookup.
void GLRenderer::UpdateRenderVariant(const GPU& gpu)
{
    bool cacheChanged = gpu.GLTexCache != TexCacheAsked;
    TexProbeAsked = gpu.GLTexProbe;
    TexCacheAsked = gpu.GLTexCache;
    int probe = (TexProbeAsked >= 1 && TexProbeAsked <= 4) ? TexProbeAsked : 0;
    bool cache = TexCacheAsked != 0 && probe == 0;
    if (cacheChanged)
    {
        CacheFailed = false;
        // made again for the new value when a polygon needs them
        DropFullShaders();
    }
    // off after a twin didn't build (TexCacheOff), until the switch changes
    cache = cache && !CacheFailed;
    // step 2 unless bit 4 (16) asks for step 1
    bool only = !(TexCacheAsked & 16);
    // step 3, bit 6 (64): the heap lookup's wrap constants from the vertex shader
    bool wrapvs = (TexCacheAsked & 64) != 0;
    // Step 4: bit 7 (128) the color plane with palette tracking; bit 8 (256, debug) cache-only programs.
    bool color = (TexCacheAsked & 128) != 0;
    bool colorOnly = color && only && (TexCacheAsked & 256) != 0;
#ifdef MELONADE_DEBUG_TOOLS
    // debug only, GPU::GLTexCache 32: the twins' source gets an #error, to test TexCacheOff
    FailTwins = (TexCacheAsked & 32) != 0;
#endif

    if (TexHeap && (cacheChanged || !cache))
        DeleteTexCache();
    if (cache && !TexHeap && !CreateTexCache(TexCacheAsked))
        cache = false;
    SetRenderVariant(probe, cache, only, wrapvs, color, colorOnly);
    // After a failed build, rebuild the heap lookup programs or drop to none; with no heap every polygon takes the old path.
    if (TexCache && !TexHeap && !CreateTexCache(TexCacheAsked))
        SetRenderVariant(TexProbe, false, false, false, false, false);
    if (TexHeap && !TexCache)
        DeleteTexCache();
}

// The heap texture (smaller in tiny mode) and TexPalLinear filled from TexPalConvBuffer; false if GL cannot make them.
bool GLRenderer::CreateTexCache(int mode)
{
    GLint maxTextureSize = 0;
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    u32 rows = maxTextureSize >= 4096 ? 4096 : 2048;
    if (mode & 4)
        rows = GLTexHeap::TinyRows;

    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}
    glActiveTexture(GL_TEXTURE2);
    glGenTextures(1, &TexHeapID);
    glBindTexture(GL_TEXTURE_2D, TexHeapID);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, 1024, rows);

    glActiveTexture(GL_TEXTURE3);
    glGenTextures(1, &TexPalLinearID);
    glBindTexture(GL_TEXTURE_2D, TexPalLinearID);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB5_A1, 256, 192, 0, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, NULL);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 192, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, TexPalConvBuffer);

    // GLTexCache 128 (measurement only): the color plane, heap size and TexPalLinear formats.
    if (mode & 128)
    {
        glActiveTexture(GL_TEXTURE4);
        glGenTextures(1, &TexColorID);
        glBindTexture(GL_TEXTURE_2D, TexColorID);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB5_A1, 1024, rows, 0, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, NULL);
    }
    GLenum error = glGetError();
    glActiveTexture(GL_TEXTURE0);
    if (error != GL_NO_ERROR)
    {
        Platform::Log(Platform::LogLevel::Warn, "GLTEXCACHE: the heap textures (1024 x %u RGBA8UI, 256 x 192 RGB5_A1%s) failed "
            "with GL error 0x%X, gltexcache stays off\n", rows, (mode & 128) ? ", the RGB5_A1 color plane" : "", error);
        DeleteTexCache();
        return false;
    }

    TexHeapRows = rows;
    TexHeap = std::make_unique<GLTexHeap>();
    TexHeap->Configure(mode, rows, TexPalConvBuffer);
    Platform::Log(Platform::LogLevel::Info, "GLTEXCACHE: on, mode %d, heap 1024 x %u texels%s\n", mode, rows,
        (mode & 128) ? ", with a color plane (step 4)" : "");
    return true;
}

void GLRenderer::DeleteTexCache()
{
    glDeleteTextures(1, &TexHeapID);
    glDeleteTextures(1, &TexPalLinearID);
    glDeleteTextures(1, &TexColorID);
    TexHeapID = TexPalLinearID = TexColorID = 0;
    TexHeapRows = 0;
    TexHeap.reset();
#ifdef MELONADE_DEBUG_TOOLS
    TexCacheStats.reset();
#endif
}

// GLTexCache: build the old-decode twins on first need; if one fails RenderFrame turns the cache off.
bool GLRenderer::PrepareFullShaders()
{
    bool fragCount = false;
#ifdef MELONADE_DEBUG_TOOLS
    fragCount = FragCounter != nullptr;
#endif
    auto build = [&](bool wbuffer, bool fetch, bool nodiscard)
    {
        int id = (nodiscard ? 4 : (int)wbuffer + (fetch ? 2 : 0)) + FullShader;
        if (RenderShader[id])
            return true;
        if (BuildRenderShader(wbuffer, fragCount && !nodiscard, fetch, nodiscard, true))
            return true;
        glDeleteProgram(RenderShader[id]);
        RenderShader[id] = 0;
        return false;
    };
    bool ok = build(false, false, false) && build(true, false, false);
    if (ok && FetchClear0)
        ok = build(false, true, false) && build(true, true, false);
    if (ok && NoDiscard)
        ok = build(false, false, true);
    // BuildRenderShader leaves its program in use
    CurShaderID = -1;
    CurRenderMode = -1;
    return ok;
}

void GLRenderer::DropFullShaders()
{
    // and their edge-marking builds (GPU::GLEdgeMark 1), made again the next edge-marking frame
    for (int base : {FullShader, EdgeShader + FullShader, EdgeLineShader + FullShader})
    {
        for (int i = base; i < base + 5; i++)
        {
            glDeleteProgram(RenderShader[i]);
            RenderShader[i] = 0;
#ifdef MELONADE_DEBUG_TOOLS
            FragPassLoc[i] = -1;
#endif
        }
    }
}

// GLEdgeMark 1: edge-marking program builds, made on the first edge-marking frame; failure drops the edge flag.
bool GLRenderer::PrepareEdgeShaders()
{
    if (EdgeShadersFailed)
        return false;

    bool fragCount = false;
#ifdef MELONADE_DEBUG_TOOLS
    fragCount = FragCounter != nullptr;
#endif
    bool built = false;
    auto build = [&](bool wbuffer, bool nodiscard, bool full)
    {
        int id = (nodiscard ? 4 : (int)wbuffer) + (full ? FullShader : 0);
        if (!RenderShader[id] || RenderShader[EdgeSet + id])
            return true;
        built = true;
        if (BuildRenderShader(wbuffer, fragCount && !nodiscard, false, nodiscard, full, EdgeSet == EdgeLineShader ? 2 : 1))
            return true;
        glDeleteProgram(RenderShader[EdgeSet + id]);
        RenderShader[EdgeSet + id] = 0;
        return false;
    };
    // the no-discard ones only in frames that use them (NoDiscard)
    bool ok = build(false, false, false) && build(true, false, false) && (!NoDiscard || build(false, true, false))
        && build(false, false, true) && build(true, false, true) && (!NoDiscard || build(false, true, true));
    if (!built)
        return true;

    // BuildRenderShader leaves its program in use
    CurShaderID = -1;
    CurRenderMode = -1;
    if (!ok && EdgeSet == EdgeLineShader)
    {
        // GPU::GLEdgeFast bit 1: the texture builds instead, for the rest of the renderer's life
        for (int i = EdgeLineShader; i < EdgeLineShader + 10; i++)
        {
            glDeleteProgram(RenderShader[i]);
            RenderShader[i] = 0;
#ifdef MELONADE_DEBUG_TOOLS
            FragPassLoc[i] = -1;
#endif
        }
        EdgeLinesFailed = true;
        EdgeSet = EdgeShader;
        Platform::Log(Platform::LogLevel::Warn, "GLEDGEMARK: the edge-marking programs with the outlines as varyings didn't build, "
            "gledgefast 2 draws them from the texture\n");
        return PrepareEdgeShaders();
    }
    if (!ok)
    {
        DropEdgeShaders();
        EdgeShadersFailed = true;
        Platform::Log(Platform::LogLevel::Warn, "GLEDGEMARK: the edge-marking render programs didn't build, gledgemark 1 draws as 0\n");
    }
    return ok;
}

void GLRenderer::DropEdgeShaders()
{
    for (int i = EdgeShader; i < EdgeLineShader + 10; i++)
    {
        glDeleteProgram(RenderShader[i]);
        RenderShader[i] = 0;
#ifdef MELONADE_DEBUG_TOOLS
        FragPassLoc[i] = -1;
#endif
    }
    EdgeShadersFailed = false;
    CurShaderID = -1;
}

// When a twin failed: log once, rebuild with both paths, and drop RenderKey_TexFull so the frame stays exact.
void GLRenderer::TexCacheOff()
{
    Platform::Log(Platform::LogLevel::Warn, "GLTEXCACHE: the render programs with the old decode path (step 2's twins) didn't build, "
        "gltexcache %d stays off until it changes\n", TexCacheAsked);
    CacheFailed = true;
    // the programs without the heap lookup, which the frames with the switch at 0 use
    SetRenderVariant(TexProbe, false, false, false, false, false);
    if (TexCache)
        Platform::Log(Platform::LogLevel::Warn, "GLTEXCACHE: the render programs without the heap lookup didn't build either\n");
    for (int i = 0; i < NumFinalPolys; i++)
    {
        PolygonList[i].TexWord = PolygonList[i].PolyData->TexParam & 0xFFFF;
        PolygonList[i].RenderKey &= ~RenderKey_TexFull;
    }
    DeleteTexCache();
    // SetRenderVariant dropped this frame's fetch and no-discard programs; they are made again now.
    if (FetchClear0 && !PrepareFetchShaders())
        Platform::Log(Platform::LogLevel::Warn, "GLTEXCACHE: the framebuffer fetch programs didn't build again, this frame's translucent draws are lost\n");
    if (NoDiscard && !PrepareNoDiscardShader())
    {
        NoDiscard = false;
        for (int i = 0; i < NumFinalPolys; i++)
            PolygonList[i].RenderKey &= ~RenderKey_NoDiscard;
    }
}

// nodiscard is RenderShader[4], Z-buffer and opaque only; full is the twin with the old decode path.
void GLRenderer::UseRenderShader(bool wbuffer, int mode, bool fetch, bool nodiscard, bool full)
{
    // GLEdgeMark 1: opaque draws of an edge-marking frame use the builds that write the edge flag.
    int twin = (full ? FullShader : 0) + (EdgeMark != 0 && mode == RenderMode_Opaque && !fetch ? EdgeSet : 0);
    if (nodiscard)
    {
        if (CurShaderID != 4 + twin)
        {
            glUseProgram(RenderShader[4 + twin]);
            CurShaderID = 4 + twin;
            CurRenderMode = -1;
        }
        return;
    }

    int id = (int)wbuffer + (fetch ? 2 : 0) + twin;
    if (CurShaderID != id)
    {
        glUseProgram(RenderShader[id]);
        CurShaderID = id;
        CurRenderMode = -1;
    }
    if (CurRenderMode != mode)
    {
        glUniform1i(RenderModeULoc[id], mode);
        CurRenderMode = mode;
    }
}

// NoDiscard_Yes: opaque polygons whose fragments always have alpha 31; NoDiscard_Scan lets the texture decide.
enum
{
    NoDiscard_No,
    NoDiscard_Yes,
    NoDiscard_Scan,
};
static int NoDiscardClass(const Polygon* polygon, bool texturing)
{
    if (polygon->Translucent || polygon->IsShadowMask || polygon->IsShadow)
        return NoDiscard_No;
    u32 attr = polygon->Attr;
    if (((attr >> 16) & 0x1F) != 31)
        return NoDiscard_No;
    u32 format = (polygon->TexParam >> 26) & 0x7;
    if (!texturing || format == 0)
        return NoDiscard_Yes;
    if (((attr >> 4) & 0x3) == 1)
        return NoDiscard_Yes;
    if (format >= 2 && format <= 4)
        return (polygon->TexParam & (1u << 29)) ? NoDiscard_Scan : NoDiscard_Yes;
    if (format == 5 || format == 7)
        return NoDiscard_Scan;
    return NoDiscard_No;
}

void SetupDefaultTexParams(GLuint tex)
{
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
}

GLRenderer::GLRenderer(GLCompositor&& compositor) noexcept :
    Renderer3D(true),
    CurGLCompositor(std::move(compositor))
{
    // GLRenderer::New() will be used to actually initialize the renderer;
    // The various glDelete* functions silently ignore invalid IDs,
    // so we can just let the destructor clean up a half-initialized renderer.
    ClearOpaqueTex();
}

std::unique_ptr<GLRenderer> GLRenderer::New() noexcept
{
    assert(glEnable != nullptr);

    std::optional<GLCompositor> compositor =  GLCompositor::New();
    if (!compositor)
        return nullptr;

    // Will be returned if the initialization succeeds,
    // or cleaned up via RAII if it fails.
    std::unique_ptr<GLRenderer> result = std::unique_ptr<GLRenderer>(new GLRenderer(std::move(*compositor)));
    compositor = std::nullopt;

    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);

    GLint maxTextureSize = 0;
    GLint maxViewportDims[2] = {};
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, maxViewportDims);
    result->MaxTargetWidth = std::min(maxTextureSize, maxViewportDims[0]);
    result->MaxTargetHeight = std::min(maxTextureSize, maxViewportDims[1]);

    glDepthRangef(0.0f, 1.0f);
    glClearDepthf(1.0f);

    if (!OpenGL::CompileVertexFragmentProgram(result->ClearShaderPlain,
            kClearVS, kClearFS,
            "ClearShader",
            {{"vPosition", 0}},
            {{"oColor", 0}, {"oAttr", 1}}))
        return nullptr;

    result->ClearUniformLoc[0] = glGetUniformLocation(result->ClearShaderPlain, "uColor");
    result->ClearUniformLoc[1] = glGetUniformLocation(result->ClearShaderPlain, "uDepth");
    result->ClearUniformLoc[2] = glGetUniformLocation(result->ClearShaderPlain, "uOpaquePolyID");
    result->ClearUniformLoc[3] = glGetUniformLocation(result->ClearShaderPlain, "uFogFlag");

    if (!OpenGL::CompileVertexFragmentProgram(result->ClearShaderBitmap,
            kClearBitmapVS, kClearBitmapFS,
            "ClearShaderBitmap",
            {{"vPosition", 0}},
            {{"oColor", 0}, {"oAttr", 1}}))
        return nullptr;

    result->ClearBitmapULoc[0] = glGetUniformLocation(result->ClearShaderBitmap, "uScale");
    result->ClearBitmapULoc[1] = glGetUniformLocation(result->ClearShaderBitmap, "uOffset");
    result->ClearBitmapULoc[2] = glGetUniformLocation(result->ClearShaderBitmap, "uOpaquePolyID");

    glUseProgram(result->ClearShaderBitmap);
    glUniform1i(glGetUniformLocation(result->ClearShaderBitmap, "TexMem"), 0);

    memset(result->RenderShader, 0, sizeof(RenderShader));

    if (!result->BuildRenderShader(false))
        return nullptr;

    if (!result->BuildRenderShader(true))
        return nullptr;

    if (!OpenGL::CompileVertexFragmentProgram(result->FinalPassEdgeShader,
            kFinalPassVS, kFinalPassEdgeFS,
            "FinalPassEdgeShader",
            {{"vPosition", 0}},
            {{"oColor", 0}}))
        return nullptr;
    if (!OpenGL::CompileVertexFragmentProgram(result->FinalPassFogShader,
            kFinalPassVS, kFinalPassFogFS,
            "FinalPassFogShader",
            {{"vPosition", 0}},
            {{"oColor", 0}}))
        return nullptr;

    GLuint uni_id = glGetUniformBlockIndex(result->FinalPassEdgeShader, "uConfig");
    glUniformBlockBinding(result->FinalPassEdgeShader, uni_id, 0);

    glUseProgram(result->FinalPassEdgeShader);
    uni_id = glGetUniformLocation(result->FinalPassEdgeShader, "DepthBuffer");
    glUniform1i(uni_id, 0);
    uni_id = glGetUniformLocation(result->FinalPassEdgeShader, "AttrBuffer");
    glUniform1i(uni_id, 1);
    result->EdgeULoc[0] = glGetUniformLocation(result->FinalPassEdgeShader, "uEdgeScale");
    result->EdgeULoc[1] = glGetUniformLocation(result->FinalPassEdgeShader, "uDepthUnbias");
    result->EdgeULoc[2] = glGetUniformLocation(result->FinalPassEdgeShader, "uClearPolyID");
    result->EdgeULoc[3] = glGetUniformLocation(result->FinalPassEdgeShader, "uClearDepth");
    result->EdgeULoc[4] = glGetUniformLocation(result->FinalPassEdgeShader, "uEdgeFast");

    uni_id = glGetUniformBlockIndex(result->FinalPassFogShader, "uConfig");
    glUniformBlockBinding(result->FinalPassFogShader, uni_id, 0);

    glUseProgram(result->FinalPassFogShader);
    uni_id = glGetUniformLocation(result->FinalPassFogShader, "DepthBuffer");
    glUniform1i(uni_id, 0);
    uni_id = glGetUniformLocation(result->FinalPassFogShader, "AttrBuffer");
    glUniform1i(uni_id, 1);


    memset(&result->ShaderConfig, 0, sizeof(ShaderConfig));

    glGenBuffers(1, &result->ShaderConfigUBO);
    glBindBuffer(GL_UNIFORM_BUFFER, result->ShaderConfigUBO);
    static_assert((sizeof(ShaderConfig) & 15) == 0);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(ShaderConfig), &result->ShaderConfig, GL_STREAM_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, result->ShaderConfigUBO);


    float clearvtx[6*2] =
    {
        -1.0, -1.0,
        1.0, 1.0,
        -1.0, 1.0,

        -1.0, -1.0,
        1.0, -1.0,
        1.0, 1.0
    };

    glGenBuffers(1, &result->ClearVertexBufferID);
    glBindBuffer(GL_ARRAY_BUFFER, result->ClearVertexBufferID);
    glBufferData(GL_ARRAY_BUFFER, sizeof(clearvtx), clearvtx, GL_STATIC_DRAW);

    glGenVertexArrays(1, &result->ClearVertexArrayID);
    glBindVertexArray(result->ClearVertexArrayID);
    glEnableVertexAttribArray(0); // position
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, (void*)(0));


    glGenBuffers(1, &result->VertexBufferID);
    glBindBuffer(GL_ARRAY_BUFFER, result->VertexBufferID);
    glBufferData(GL_ARRAY_BUFFER, sizeof(VertexBuffer), nullptr, GL_DYNAMIC_DRAW);

    glGenVertexArrays(1, &result->VertexArrayID);
    glBindVertexArray(result->VertexArrayID);
    glEnableVertexAttribArray(0); // position
    glVertexAttribIPointer(0, 4, GL_UNSIGNED_SHORT, 7*4, (void*)(0));
    glEnableVertexAttribArray(1); // color
    glVertexAttribIPointer(1, 4, GL_UNSIGNED_BYTE, 7*4, (void*)(2*4));
    glEnableVertexAttribArray(2); // texcoords
    glVertexAttribIPointer(2, 2, GL_SHORT, 7*4, (void*)(3*4));
    glEnableVertexAttribArray(3); // attrib
    glVertexAttribIPointer(3, 3, GL_UNSIGNED_INT, 7*4, (void*)(4*4));

    // GLEdgeMark 1: where a vertex's polygon outline is in EdgeTex, written only in edge-marking frames.
    glGenBuffers(1, &result->EdgeInfoBufferID);
    glBindBuffer(GL_ARRAY_BUFFER, result->EdgeInfoBufferID);
    glBufferData(GL_ARRAY_BUFFER, sizeof(EdgeInfoBuffer), nullptr, GL_DYNAMIC_DRAW);
    glEnableVertexAttribArray(4); // edge info
    glVertexAttribIPointer(4, 1, GL_UNSIGNED_INT, 4, (void*)(0));

    // GLEdgeFast bit 1: up to 4 edges of a vertex's polygon, written only in frames that use them.
    glGenBuffers(1, &result->EdgeLineBufferID);
    glBindBuffer(GL_ARRAY_BUFFER, result->EdgeLineBufferID);
    glBufferData(GL_ARRAY_BUFFER, sizeof(EdgeLineBuffer), nullptr, GL_DYNAMIC_DRAW);
    for (int i = 0; i < 3; i++)
    {
        glEnableVertexAttribArray(5 + i); // edge lines
        glVertexAttribPointer(5 + i, 4, GL_FLOAT, GL_FALSE, 12*4, (void*)(uintptr_t)(i*16));
    }

    glGenBuffers(1, &result->IndexBufferID);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, result->IndexBufferID);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(IndexBuffer), nullptr, GL_DYNAMIC_DRAW);

    glGenFramebuffers(1, &result->MainFramebuffer);
    glGenFramebuffers(1, &result->DownscaleFramebuffer);

    // color buffers
    glGenTextures(1, &result->ColorBufferTex);
    SetupDefaultTexParams(result->ColorBufferTex);

    // depth/stencil buffer
    glGenTextures(1, &result->DepthBufferTex);
    SetupDefaultTexParams(result->DepthBufferTex);

    // attribute buffer
    // R: opaque polyID (for edgemarking)
    // G: edge flag
    // B: fog flag
    glGenTextures(1, &result->AttrBufferTex);
    SetupDefaultTexParams(result->AttrBufferTex);

    // downscale framebuffer for display capture (always 256x192)
    glGenTextures(1, &result->DownScaleBufferTex);
    SetupDefaultTexParams(result->DownScaleBufferTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, 256, 192, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glEnable(GL_BLEND);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_MAX);

    glGenBuffers(1, &result->PixelbufferID);
    glGenBuffers(1, &result->EarlyPixelbufferID);

    glActiveTexture(GL_TEXTURE0);
    glGenTextures(1, &result->TexMemID);
    glBindTexture(GL_TEXTURE_2D, result->TexMemID);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_R8UI, 1024, 512, 0, GL_RED_INTEGER, GL_UNSIGNED_BYTE, NULL);

    glActiveTexture(GL_TEXTURE1);
    glGenTextures(1, &result->TexPalMemID);
    glBindTexture(GL_TEXTURE_2D, result->TexPalMemID);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB5_A1, 1024, 48, 0, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, NULL);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // Detect coherent color-target fetch with glGetStringi, compared whole, using only the EXT extension.
    {
        GLint numExtensions = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &numExtensions);
        auto hasExtension = [numExtensions](const char* name)
        {
            for (GLint e = 0; e < numExtensions; e++)
            {
                const char* extension = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)e);
                if (extension && strcmp(extension, name) == 0)
                    return true;
            }
            return false;
        };
        result->HasFramebufferFetch = hasExtension("GL_EXT_shader_framebuffer_fetch");
#ifdef MELONADE_DEBUG_TOOLS
        Platform::Log(Platform::LogLevel::Info, "GLTRANS: framebuffer fetch GL_EXT_shader_framebuffer_fetch=%d "
            "GL_ARM_shader_framebuffer_fetch=%d GL_EXT_shader_framebuffer_fetch_non_coherent=%d\n",
            result->HasFramebufferFetch ? 1 : 0,
            hasExtension("GL_ARM_shader_framebuffer_fetch") ? 1 : 0,
            hasExtension("GL_EXT_shader_framebuffer_fetch_non_coherent") ? 1 : 0);
#endif
    }

    return result;
}

GLRenderer::~GLRenderer()
{
    assert(glDeleteTextures != nullptr);

    glDeleteTextures(1, &TexMemID);
    glDeleteTextures(1, &TexPalMemID);
    DeleteTexCache();

    glDeleteFramebuffers(1, &MainFramebuffer);
    glDeleteFramebuffers(1, &DownscaleFramebuffer);
    glDeleteTextures(1, &ColorBufferTex);
    glDeleteTextures(1, &KeptColorTex);
    glDeleteTextures(1, &SpareColorTex);
    FreeDepthOut();
    glDeleteFramebuffers(1, &DepthResolveFB);
    glDeleteProgram(DepthResolveShader);
    glDeleteTextures(1, &DepthBufferTex);
    glDeleteTextures(1, &AttrBufferTex);
    glDeleteTextures(1, &DownScaleBufferTex);
    glDeleteBuffers(1, &PixelbufferID);
    glDeleteBuffers(1, &EarlyPixelbufferID);

    glDeleteVertexArrays(1, &VertexArrayID);
    glDeleteBuffers(1, &VertexBufferID);
    glDeleteBuffers(1, &IndexBufferID);
    glDeleteBuffers(1, &EdgeInfoBufferID);
    glDeleteBuffers(1, &EdgeLineBufferID);
    glDeleteTextures(1, &EdgeTexID);
    glDeleteVertexArrays(1, &ClearVertexArrayID);
    glDeleteBuffers(1, &ClearVertexBufferID);

    glDeleteBuffers(1, &ShaderConfigUBO);

    for (int i = 0; i < NumRenderShaders; i++)
    {
        if (!RenderShader[i]) continue;
        glDeleteProgram(RenderShader[i]);
    }
    glDeleteProgram(ClearShaderPlain);
    glDeleteProgram(ClearShaderBitmap);
    glDeleteProgram(FinalPassEdgeShader);
    glDeleteProgram(FinalPassFogShader);

    if (ShadowLogQueries[0]) glDeleteQueries(64, ShadowLogQueries);
    DropPaceFences();

#ifdef MELONADE_DEBUG_TOOLS
    // their GL objects, while the context is still current
    glDeleteProgram(CoverShader);
    glDeleteProgram(CoverAlphaShader);
    Timers.reset();
    FragCounter.reset();
    Hash3D.reset();
#endif
}

void GLRenderer::Reset(GPU& gpu)
{
    // Held wings, hi-res capture copies and the filtered 2D map belong to the old scene.
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    TexMemDirtyAll = true;
    // TexMemDirtyAll drops them at the next frame anyway (every chunk counts as changed)
    ClearOpaqueTex();
    // GPU::GLTexCache: the same, the heap would only rehash everything at its next use
    if (TexHeap)
        TexHeap->Clear();
    // and the texture hashes
    if (TexHashes)
        TexHashes->Clear();
    TargetsChanged = true;
    EarlyCapture = false;
    // pacing starts over with the new console
    DropPaceFences();
    ResetAdaptive();
}

void GLRenderer::SetHiddenTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxHiddenTextures);
    if (count == NumHiddenTextures && std::equal(hashes, hashes + count, HiddenTextures.begin()))
        return;
    std::copy_n(hashes, count, HiddenTextures.begin());
    NumHiddenTextures = count;
    HiddenTexturesChanged = true;
}

void GLRenderer::SetLightTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxLightTextures);
    if (count == NumLightTextures && std::equal(hashes, hashes + count, LightTextures.begin()))
        return;
    std::copy_n(hashes, count, LightTextures.begin());
    NumLightTextures = count;
    LightTexturesChanged = true;
}

void GLRenderer::SetUiTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxUiTextures);
    if (count == NumUiTextures && std::equal(hashes, hashes + count, UiTextures.begin()))
        return;
    std::copy_n(hashes, count, UiTextures.begin());
    NumUiTextures = count;
    UiTexturesChanged = true;
}

void GLRenderer::SetFocusTextures(const u32* hashes, u32 count)
{
    count = std::min(count, MaxFocusTextures);
    if (count == NumFocusTextures && std::equal(hashes, hashes + count, FocusTextures.begin()))
        return;
    std::copy_n(hashes, count, FocusTextures.begin());
    NumFocusTextures = count;
    FocusTexturesChanged = true;
}

void GLRenderer::SetTextureListing(bool on)
{
    if (on && !TexList)
    {
        TexList = std::make_unique<TextureList>();
        TexList->Entries.reserve(TextureList::MaxEntries);
    }
    else if (!on)
        TexList.reset();
}

bool GLRenderer::HidesTexture(u32 hash) const
{
    return std::find(HiddenTextures.begin(), HiddenTextures.begin() + NumHiddenTextures, hash) != HiddenTextures.begin() + NumHiddenTextures;
}

bool GLRenderer::LightsTexture(u32 hash) const
{
    return std::find(LightTextures.begin(), LightTextures.begin() + NumLightTextures, hash) != LightTextures.begin() + NumLightTextures;
}

bool GLRenderer::UiTexture(u32 hash) const
{
    return std::find(UiTextures.begin(), UiTextures.begin() + NumUiTextures, hash) != UiTextures.begin() + NumUiTextures;
}

bool GLRenderer::FocusTexture(u32 hash) const
{
    return std::find(FocusTextures.begin(), FocusTextures.begin() + NumFocusTextures, hash) != FocusTextures.begin() + NumFocusTextures;
}

// SceneFocus: a focus-textured polygon wins only if its box is bigger, so slivers and reflections do not take it.
void GLRenderer::NoteFocus(const Polygon* polygon)
{
    if (polygon->NumVertices == 0)
        return;
    s32 box[4] = {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN};
    for (u32 v = 0; v < polygon->NumVertices; v++)
    {
        const s32* position = polygon->Vertices[v]->FinalPosition;
        box[0] = std::min(box[0], position[0]);
        box[1] = std::min(box[1], position[1]);
        box[2] = std::max(box[2], position[0]);
        box[3] = std::max(box[3], position[1]);
    }
    const s64 area = (s64)(box[2] - box[0]) * (box[3] - box[1]);
    if (area <= SceneFocusArea)
        return;
    SceneFocusArea = area;
    SceneFocus.Found = true;
    SceneFocus.Depth = (u32)polygon->FinalZ[0];
}

// TexList: [polygon], whose texture's hash is [hash], counted with the others of its texture this frame
void GLRenderer::ListTexture(const Polygon* polygon, u32 hash, bool hidden, bool light, bool ui, bool focus)
{
    std::vector<TextureListEntry>& entries = TexList->Entries;
    const u32 texparam = polygon->TexParam & 0x3FF0FFFF;
    // polygons in a row mostly share a texture, so the search starts from the newest
    auto it = std::find_if(entries.rbegin(), entries.rend(),
                           [&](const TextureListEntry& e) { return e.TexParam == texparam && e.TexPalette == polygon->TexPalette; });
    TextureListEntry* entry;
    if (it != entries.rend())
        entry = &*it;
    else if (entries.size() < TextureList::MaxEntries)
    {
        entries.push_back({hash, texparam, polygon->TexPalette, 0, 0, {INT32_MAX, INT32_MAX, INT32_MIN, INT32_MIN},
                           (u8)((polygon->Attr >> 16) & 0x1F), (u8)((polygon->Attr >> 24) & 0x3F), hidden, light, ui, focus});
        entry = &entries.back();
    }
    else
        return;

    entry->Polygons++;
    if (polygon->Translucent)
        entry->Translucent++;
    for (u32 v = 0; v < polygon->NumVertices; v++)
    {
        const s32* position = polygon->Vertices[v]->FinalPosition;
        entry->Box[0] = std::min(entry->Box[0], position[0]);
        entry->Box[1] = std::min(entry->Box[1], position[1]);
        entry->Box[2] = std::max(entry->Box[2], position[0]);
        entry->Box[3] = std::max(entry->Box[3], position[1]);
    }
}

void GLRenderer::SetBetterPolygons(bool betterpolygons) noexcept
{
    SetRenderSettings(betterpolygons, ScaleFactor);
}

void GLRenderer::SetScaleFactor(int scale) noexcept
{
    SetRenderSettings(BetterPolygons, scale);
}


bool GLRenderer::TargetFits(int width, int scale) const noexcept
{
    return width == WideMelon::NativeWidth || MaxTargetWidth <= 0 || width * scale <= MaxTargetWidth;
}

// With a margin the output is (384+2+2 x margin) x scale tall; the 3D's scale is the one checked.
bool GLRenderer::MarginFits(int margin, int scale) const noexcept
{
    return margin == 0 || MaxTargetHeight <= 0 || (384 + 2 + 2 * margin) * scale <= MaxTargetHeight;
}

// Targets and the compositor output must fit a texture and viewport; 16x needs 4096 x 6176; an unread limit counts as none.
bool GLRenderer::ScaleFits(int scale) const noexcept
{
    return (MaxTargetWidth <= 0 || WideMelon::NativeWidth * scale <= MaxTargetWidth) &&
           (MaxTargetHeight <= 0 || (384 + 2) * scale <= MaxTargetHeight);
}

// the largest scale up to the one asked for that fits the GPU's limits, logged when it's smaller
int GLRenderer::FitScale(int scale) const noexcept
{
    int fit = std::max(scale, 1);
    while (fit > 1 && !ScaleFits(fit))
        fit--;
    if (fit < scale)
        Platform::Log(Platform::LogLevel::Warn, "OpenGL renderer: %dx doesn't fit the GPU's %dx%d texture and viewport limit, using %dx\n",
            scale, MaxTargetWidth, MaxTargetHeight, fit);
    return fit;
}

int GLRenderer::ResolveViewWidth(int width, int scale) noexcept
{
    if (width == WideMelon::NativeWidth)
        return width;

    if (!TargetFits(width, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: %dx%d does not fit in %d, using native width\n",
            width, scale, MaxTargetWidth);
        return WideMelon::NativeWidth;
    }

    if (!CurGLCompositor.PrepareWide())
        return WideMelon::NativeWidth;

    return width;
}

int GLRenderer::ResolveViewMargin(int margin, int width, int scale) noexcept
{
    margin = WideMelon::SanitizeMargin(margin, width);
    if (!MarginFits(margin, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: a margin of %d at %dx does not fit in %d rows, using none\n",
            margin, scale, MaxTargetHeight);
        return 0;
    }
    return margin;
}

void GLRenderer::SetViewWidth(int width) noexcept
{
    RequestedViewWidth = WideMelon::SanitizeWidth(width);

    // The scale decides whether it fits; otherwise the first SetRenderSettings resolves it, margin with the width.
    if (ScaleFactor > 0)
    {
        ViewWidth = ResolveViewWidth(RequestedViewWidth, ScaleFactor);
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
        ResolveViewShift();
    }
}

void GLRenderer::SetViewMargin(int margin) noexcept
{
    RequestedViewMargin = std::clamp(margin, 0, WideMelon::MaxMargin);
    if (ScaleFactor > 0)
    {
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
        ResolveViewShift();
    }
}

void GLRenderer::SetViewShift(int x, int y) noexcept
{
    RequestedViewShiftX = std::clamp(x, -WideMelon::MaxWidth, WideMelon::MaxWidth);
    RequestedViewShiftY = std::clamp(y, -WideMelon::MaxMargin, WideMelon::MaxMargin);
    ResolveViewShift();
}

// the shift new geometry gets: the one asked for, within the view's columns and rows on each side
void GLRenderer::ResolveViewShift() noexcept
{
    ViewShiftX = WideMelon::ClampShift(RequestedViewShiftX, (ViewWidth - WideMelon::NativeWidth) / 2);
    ViewShiftY = WideMelon::ClampShift(RequestedViewShiftY, ViewMargin);
}

void GLRenderer::SetRenderSettings(bool betterpolygons, int scale) noexcept
{
    // GetScaleFactor is the scale that's used, which the frontend sizes its textures by
    scale = FitScale(scale);
    ViewWidth = ResolveViewWidth(RequestedViewWidth, scale);
    ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, scale);
    ResolveViewShift();

    TargetView target {TargetWidth, 0, TargetShiftX, 0};
    if (!TargetFits(target.Width, scale))
        target = {ViewWidth, 0, ViewShiftX, 0};
    target.Margin = WideMelon::SanitizeMargin(TargetMargin, target.Width);
    target.ShiftY = WideMelon::ClampShift(TargetShiftY, target.Margin);
    if (!MarginFits(target.Margin, scale))
    {
        target.Margin = WideMelon::SanitizeMargin(ViewMargin, target.Width);
        target.ShiftY = WideMelon::ClampShift(ViewShiftY, target.Margin);
    }

    ResizeTargets(betterpolygons, scale, target);
}

// GPU::OutputCap: the targets stay as they are, only the compositor's output follows the need
void GLRenderer::SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept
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
            CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(ScaleFactor, need, anyRatio), ScaleFactor, TargetWidth, TargetMargin,
                                              TargetShiftX, TargetShiftY);
    }

    // debug: a line when the cap's outcome or its reason changes
    CurGLCompositor.LogOutputCap(gpu, frontendNeed);
}

// true when anything changed
bool GLRenderer::ResizeTargets(bool betterpolygons, int scale, const TargetView& target) noexcept
{
    if (betterpolygons == BetterPolygons && scale == ScaleFactor && target == CurrentTarget())
        return false;

    // only SetRenderSettings changes these, between frames, so the next Blit comes before the next
    // render (see FillNewColorBuffer). a resize at the render is drawn over right after
    const bool betweenFrames = betterpolygons != BetterPolygons || scale != ScaleFactor;
    const bool lastFrameFits = ScaleFactor > 0 && target == CurrentTarget();
    const int lastW = ScreenW, lastH = ScreenH;

    CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(scale, OutputNeed, OutputAnyRatio), scale, target.Width, target.Margin,
                                      target.ShiftX, target.ShiftY);
    ScaleFactor = scale;
    TargetWidth = target.Width;
    TargetMargin = target.Margin;
    TargetShiftX = target.ShiftX;
    TargetShiftY = target.ShiftY;
    BetterPolygons = betterpolygons;
    TargetsChanged = true;
    // the pixel buffers are reallocated below
    EarlyCapture = false;

    ScreenW = target.Width * scale;
    ScreenH = (192 + 2 * target.Margin) * scale;

    // Keep nothing here: a kept frame lives only until the Blit, and KeepFrameForBlit refuses a resizing render.
    glDeleteTextures(1, &SpareColorTex);
    glDeleteTextures(1, &KeptColorTex);
    SpareColorTex = KeptColorTex = 0;
    // the same for the frontend's depth, which the next render resolves again at the new size
    FreeDepthOut();

    // a new color buffer, not the old one at the new size, so the last render can be copied over
    const GLuint lastColorTex = ColorBufferTex;
    glGenTextures(1, &ColorBufferTex);
    SetupDefaultTexParams(ColorBufferTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, ScreenW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glBindTexture(GL_TEXTURE_2D, DepthBufferTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_DEPTH24_STENCIL8, ScreenW, ScreenH, 0, GL_DEPTH_STENCIL, GL_UNSIGNED_INT_24_8, NULL);
    // RGB as the edge and fog passes read it, A the other-camera tag for the frontend's depth (TagCamera)
    glBindTexture(GL_TEXTURE_2D, AttrBufferTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, ScreenW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    GLenum fbassign[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};

    glBindFramebuffer(GL_FRAMEBUFFER, MainFramebuffer);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ColorBufferTex, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, DepthBufferTex, 0);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, AttrBufferTex, 0);
    if (betweenFrames)
        FillNewColorBuffer(lastColorTex, lastFrameFits ? lastW : 0, lastH);
    glDrawBuffers(2, fbassign);

    // after the fill, which reads the last color buffer through it
    glBindFramebuffer(GL_FRAMEBUFFER, DownscaleFramebuffer);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, DownScaleBufferTex, 0);
    glDeleteTextures(1, &lastColorTex);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, PixelbufferID);
    glBufferData(GL_PIXEL_PACK_BUFFER, 256*192*4, NULL, GL_DYNAMIC_READ);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, EarlyPixelbufferID);
    glBufferData(GL_PIXEL_PACK_BUFFER, 256*192*4, NULL, GL_DYNAMIC_READ);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    //glLineWidth(scale);
    //glLineWidth(1.5);
    return true;
}

// a resize between frames: the next frame's Blit (at line 192, or after the line-215 render from
// the color buffer KeepColorBuffer keeps) and its line-0 capture readback read the new color
// buffer before any render draws it. so it gets the last render, scaled (the frame the Blit would
// have shown, at the old scale for one frame), or, with no last render of the same view
// ([lastW] 0), no 3D: transparent, so the compositor shows the 2D beneath. MainFramebuffer is
// bound with the new buffers attached
void GLRenderer::FillNewColorBuffer(GLuint lastColorTex, int lastW, int lastH) noexcept
{
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (scissor)
        glDisable(GL_SCISSOR_TEST);
    // the copy and the clear go to the color buffer only, not the attr buffer
    GLenum colorOnly = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &colorOnly);

    if (lastW > 0)
    {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, DownscaleFramebuffer);
        glFramebufferTexture(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, lastColorTex, 0);
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        // nearest, so the alpha the compositor reads stays one of the render's
        glBlitFramebuffer(0, 0, lastW, lastH, 0, 0, ScreenW, ScreenH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    }
    else
    {
        const GLfloat transparent[4] = {0, 0, 0, 0};
        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glClearBufferfv(GL_COLOR, 0, transparent);
    }

    if (scissor)
        glEnable(GL_SCISSOR_TEST);
}

// The view RenderFrame sizes for: the native 256 x 192 plus whatever the view or polygons extend; shrinks only after new geometry.
GLRenderer::TargetView GLRenderer::FrameTarget(const GPU& gpu) noexcept
{
    const GPU3D& gpu3d = gpu.GPU3D;
    const int viewWing = (ViewWidth - WideMelon::NativeWidth) / 2;
    const int renderWing = (gpu3d.RenderViewWidth - WideMelon::NativeWidth) / 2;
    const int left = std::max(viewWing + ViewShiftX, renderWing + gpu3d.RenderViewShiftX);
    int right = std::max(viewWing - ViewShiftX, renderWing - gpu3d.RenderViewShiftX);
    right += (left + right) & 1;
    TargetView target {WideMelon::NativeWidth + left + right, 0, (left - right) / 2, 0};
    if (target.Width > WideMelon::MaxWidth || !TargetFits(target.Width, ScaleFactor) ||
        (target.Width != WideMelon::NativeWidth && !CurGLCompositor.PrepareWide()))
        target = {ViewWidth, 0, ViewShiftX, 0};
    if (target.Width == WideMelon::NativeWidth)
        return target;

    const int viewMargin = gpu.WideY ? ViewMargin : 0;
    const int viewShiftY = gpu.WideY ? ViewShiftY : 0;
    const int top = std::max(viewMargin + viewShiftY, gpu3d.RenderViewMargin + gpu3d.RenderViewShiftY);
    int bottom = std::max(viewMargin - viewShiftY, gpu3d.RenderViewMargin - gpu3d.RenderViewShiftY);
    bottom += (top + bottom) & 1;
    target.Margin = (top + bottom) / 2;
    target.ShiftY = (top - bottom) / 2;
    if (target.Margin > WideMelon::MaxMargin || !MarginFits(target.Margin, ScaleFactor))
    {
        target.Margin = viewMargin;
        target.ShiftY = viewShiftY;
    }
    return target;
}

// The compositor's size follows the targets, so a resizing render gets the Blit first; else the spare buffer is used.
bool GLRenderer::KeepFrameForBlit(const GPU& gpu)
{
    if (FrameTarget(gpu) != CurrentTarget())
        return false;

    KeepRequested = true;
    return true;
}

// The render draws into the spare color buffer and the replaced frame is kept for the Blit.
void GLRenderer::KeepColorBuffer() noexcept
{
    if (!SpareColorTex)
    {
        glGenTextures(1, &SpareColorTex);
        SetupDefaultTexParams(SpareColorTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, ScreenW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    }

    KeptColorTex = ColorBufferTex;
    ColorBufferTex = SpareColorTex;
    SpareColorTex = 0;

    glBindFramebuffer(GL_FRAMEBUFFER, MainFramebuffer);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, ColorBufferTex, 0);

    // the frontend's depth goes with its color buffer
    if (DepthWanted)
    {
        KeptDepthOutTex = DepthOutTex;
        KeptDepthOutValid = DepthOutValid;
        KeptDepthOutCamera = DepthOutCamera;
        DepthOutTex = SpareDepthOutTex;
        DepthOutValid = false;
        DepthOutCamera = {};
        SpareDepthOutTex = 0;
    }
}

void GLRenderer::FreeDepthOut() noexcept
{
    glDeleteTextures(1, &DepthOutTex);
    glDeleteTextures(1, &KeptDepthOutTex);
    glDeleteTextures(1, &SpareDepthOutTex);
    DepthOutTex = KeptDepthOutTex = SpareDepthOutTex = 0;
    DepthOutValid = KeptDepthOutValid = false;
    DepthOutCamera = KeptDepthOutCamera = {};
    DepthResolveAttached = 0;
}

// A scene camera as the frontend gets it: 20.12 as exact floats, viewport as left, top, width, height.
DepthCamera GLRenderer::ToDepthCamera(const GPU3D::SceneCamera& camera) noexcept
{
    DepthCamera out;
    if (camera.Index == GPU3D::NoSceneCamera)
        return out;
    for (int i = 0; i < 16; i++)
        out.Proj[i] = (float)camera.Proj[i] / 4096.0f;
    out.Viewport = {(float)camera.Viewport[0], (float)camera.Viewport[3], (float)camera.Viewport[4], (float)camera.Viewport[5]};
    out.Valid = camera.Valid;
    return out;
}

// The frontend's depth pass into DepthOutTex; a failure leaves the frontend without depth, never the frame.
void GLRenderer::ResolveDepth(const GPU3D& gpu3d) noexcept
{
    DepthOutValid = false;
    DepthOutCamera = {};
    if (DepthResolveFailed)
        return;
    if (!DepthResolveShader)
    {
        if (!OpenGL::CompileVertexFragmentProgram(DepthResolveShader, kFinalPassVS, kDepthResolveFS, "DepthResolveShader",
                                                  {{"vPosition", 0}}, {{"oColor", 0}}))
        {
            DepthResolveFailed = true;
            Platform::Log(Platform::LogLevel::Error, "the depth resolve program didn't build, so the frontend gets no depth\n");
            return;
        }
        glUseProgram(DepthResolveShader);
        glUniform1i(glGetUniformLocation(DepthResolveShader, "DepthBuffer"), 0);
        glUniform1i(glGetUniformLocation(DepthResolveShader, "AttrBuffer"), 1);
        DepthResolveWBufferLoc = glGetUniformLocation(DepthResolveShader, "uWBuffer");
        glGenFramebuffers(1, &DepthResolveFB);
    }

    if (!DepthOutTex)
    {
        glGenTextures(1, &DepthOutTex);
        SetupDefaultTexParams(DepthOutTex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, ScreenW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
    }
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, DepthResolveFB);
    if (DepthResolveAttached != DepthOutTex)
    {
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, DepthOutTex, 0);
        DepthResolveAttached = DepthOutTex;
        DepthResolveComplete = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (!DepthResolveComplete)
        {
            // given up on, so RenderFrame doesn't draw every skipped frame again for depth it never gets
            DepthResolveFailed = true;
            Platform::Log(Platform::LogLevel::Error, "the depth resolve target is incomplete (%dx%d), so the frontend gets no depth\n", ScreenW, ScreenH);
        }
    }

    if (DepthResolveComplete)
    {
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_STENCIL_TEST);
        glDisable(GL_BLEND);
        glDisable(GL_SCISSOR_TEST);
        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glViewport(0, 0, ScreenW, ScreenH);
        // every polygon of a scene shares its W-buffer setting
        const bool wbuffer = gpu3d.RenderNumPolygons && gpu3d.RenderPolygonRAM[0]->WBuffer;
        glUseProgram(DepthResolveShader);
        glUniform1i(DepthResolveWBufferLoc, wbuffer ? 1 : 0);
        // units 0 and 1 are bound again before the next render (RenderFrame) and the compositor's draws
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, AttrBufferTex);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, DepthBufferTex);
        glBindBuffer(GL_ARRAY_BUFFER, ClearVertexBufferID);
        glBindVertexArray(ClearVertexArrayID);
        glDrawArrays(GL_TRIANGLES, 0, 2*3);
        DepthOutValid = true;
        // a scene without polygons has nothing to rebuild, and no focus
        DepthOutCamera = gpu3d.RenderNumPolygons ? ToDepthCamera(gpu3d.RenderCamera) : DepthCamera {};
        DepthOutCamera.Focus = gpu3d.RenderNumPolygons ? SceneFocus : DepthFocus {};
        DepthOutCamera.Focus.WBuffer = wbuffer;
        DepthOutCamera.Focus.Scene = ++DepthScenes;
    }
    // what the rest of RenderFrame expects bound
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, MainFramebuffer);
}


void GLRenderer::SetupPolygon(GLRenderer::RendererPolygon* rp, Polygon* polygon) const
{
    rp->PolyData = polygon;
    rp->TexWord = polygon->TexParam & 0xFFFF;

    // render key: depending on what we're drawing
    // opaque polygons:
    // - depthfunc
    // -- alpha=0
    // regular translucent polygons:
    // - depthfunc
    // -- depthwrite
    // --- polyID
    // ---- need opaque
    // shadow mask polygons:
    // - depthfunc?????
    // shadow polygons:
    // - depthfunc
    // -- depthwrite
    // --- polyID

    rp->RenderKey = (polygon->Attr >> 14) & 0x1; // bit14 - depth func
    if (!polygon->IsShadowMask)
    {
        if (polygon->Translucent)
        {
            if (polygon->IsShadow) rp->RenderKey |= 0x20000;
            else                   rp->RenderKey |= 0x10000;
            rp->RenderKey |= (polygon->Attr >> 10) & 0x2; // bit11 - depth write
            rp->RenderKey |= (polygon->Attr >> 13) & 0x4; // bit15 - fog
            rp->RenderKey |= (polygon->Attr & 0x3F000000) >> 16; // polygon ID
            if ((polygon->Attr & 0x001F0000) == 0x001F0000) // need opaque
                rp->RenderKey |= 0x4000;
        }
        else
        {
            if ((polygon->Attr & 0x001F0000) == 0)
                rp->RenderKey |= 0x2;
            rp->RenderKey |= (polygon->Attr & 0x3F000000) >> 16; // polygon ID
        }
    }
    else
    {
        rp->RenderKey |= 0x30000;
    }
}

// A vertex's 16-bit depth plus a shift back to 24; PreciseDepth puts the dropped bits in 0-3 and 20-23.
static inline void PackDepth(u32 depth, bool precise, u32& z, u32& zattr)
{
    z = depth;
    u32 zshift = 0;
    while (z > 0xFFFF) { z >>= 1; zshift++; }
    zattr = zshift << 16;
    if (precise && zshift <= 8)
    {
        u32 low = depth & ((1u << zshift) - 1);
        zattr |= (low & 0xF) | ((low & 0xF0) << 16);
    }
}

u32* GLRenderer::SetupVertex(const Polygon* poly, int vid, const Vertex* vtx, u32 vtxattr, u32 texword, u32* vptr) const
{
    u32 w = poly->FinalW[vid];

    u32 alpha = (poly->Attr >> 16) & 0x1F;

    // Z should always fit within 16 bits, so it's okay to do this
    u32 z, zattr;
    PackDepth(poly->FinalZ[vid], poly->PreciseDepth, z, zattr);

    // in 1/(1 << PosFrac) target pixels (GPU::GLSeams), whole target pixels without it
    u32 x, y;
    if (ScaleFactor > 1)
    {
        x = HiresToPos(vtx->HiresPosition[0] * ScaleFactor);
        y = HiresToPos(vtx->HiresPosition[1] * ScaleFactor);
    }
    else
    {
        x = vtx->FinalPosition[0] << PosFrac;
        y = vtx->FinalPosition[1] << PosFrac;
    }

    // correct nearly-vertical edges that would look vertical on the DS
    /*{
        int vtopid = vid - 1;
        if (vtopid < 0) vtopid = poly->NumVertices-1;
        Vertex* vtop = poly->Vertices[vtopid];
        if (vtop->FinalPosition[1] >= vtx->FinalPosition[1])
        {
            vtopid = vid + 1;
            if (vtopid >= poly->NumVertices) vtopid = 0;
            vtop = poly->Vertices[vtopid];
        }
        if ((vtop->FinalPosition[1] < vtx->FinalPosition[1]) &&
            (vtx->FinalPosition[0] == vtop->FinalPosition[0]-1))
        {
            if (ScaleFactor > 1)
                x = (vtop->HiresPosition[0] * ScaleFactor) >> 4;
            else
                x = vtop->FinalPosition[0];
        }
    }*/

    if (WideFrame)
        x = WideVertexX(vtx->HiresPosition[0]);
    if (WideFrameY)
        y = WideVertexY(vtx->HiresPosition[1]);

    *vptr++ = std::min(x, 0xFFFFu) | (std::min(y, 0xFFFFu) << 16);
    *vptr++ = z | (w << 16);

    *vptr++ =  (vtx->FinalColor[0] >> 1) |
              ((vtx->FinalColor[1] >> 1) << 8) |
              ((vtx->FinalColor[2] >> 1) << 16) |
              (alpha << 24);

    *vptr++ = (u16)vtx->TexCoords[0] | ((u16)vtx->TexCoords[1] << 16);

    // Split TexParam into 2 because some GPUs don't have 32 bit ints. TexPalette only uses 13 bits
    // The texword is TexParam & 0xFFFF, or the heap offset when GLTexCache is on.
    *vptr++ = vtxattr | zattr;
    *vptr++ = texword;
    *vptr++ = (poly->TexParam >> 16 ) | (poly->TexPalette << 16);

    return vptr;
}

// Hi-res position times scale in 1/(1 << PosFrac) target pixels; without GLSeams bit 0 it is truncated.
u32 GLRenderer::HiresToPos(s32 scaled) const
{
    if (PosSub)
        return (((u32)scaled << PosFrac) + (8u >> PosFrac)) >> 4;
    return ((u32)scaled >> 4) << PosFrac;
}

// wide views always go through the hi-res position, which GPU3D already placed on the wide target
u32 GLRenderer::WideVertexX(s32 hiresx) const
{
    return HiresToPos(std::max(hiresx + WideXAdjust, 0) * ScaleFactor);
}

// and Y with a margin (camera stage 2), on the target's rows, which start TargetTop() rows above DS line 0
u32 GLRenderer::WideVertexY(s32 hiresy) const
{
    return HiresToPos(std::max(hiresy + WideYAdjust, 0) * ScaleFactor);
}

// The target row a polygon line starts at: the squeeze maps 192 lines over the whole view, clamped to it.
int GLRenderer::TargetRow(int line) const noexcept
{
    if (!WideFrameY)
        return line * ScaleFactor;
    // in the target's rows at the scale, as a line's edge lands between native rows when stretched
    int row = line * (192 + 2 * FrameMargin) * ScaleFactor / 192 + (TargetTop() - FrameTop) * ScaleFactor;
    return std::clamp(row, 0, ScreenH);
}

void GLRenderer::BuildPolygons(GLRenderer::RendererPolygon* polygons, int npolys)
{
    u32* vptr = &VertexBuffer[0];
    u32 vidx = 0;

    u32 iidx = 0;
    u32 sidx = 0;
    NumEdges = 0;

    for (int i = 0; i < npolys; i++)
    {
        RendererPolygon* rp = &polygons[i];
        Polygon* poly = rp->PolyData;

        rp->IndicesOffset = iidx;
        rp->NumIndices = 0;

        u32 vidx_first = vidx;

        u32 polyattr = poly->Attr;

        u32 alpha = (polyattr >> 16) & 0x1F;

        u32 vtxattr = polyattr & 0x1F00C8F0;
        if (poly->FacingView) vtxattr |= (1<<8);
        if (poly->WBuffer)    vtxattr |= (1<<9);
        if (TagCamera != GPU3D::NoSceneCamera && poly->Camera != TagCamera) vtxattr |= VtxAttr_OtherCamera;
        if (rp->Light)        vtxattr |= VtxAttr_Light;
        if (rp->Ui)           vtxattr |= VtxAttr_Ui;

        // assemble vertices
        if (poly->Type == 1) // line
        {
            rp->PrimType = GL_LINES;

            u32 lastx, lasty;
            int nout = 0;
            for (u32 j = 0; j < poly->NumVertices; j++)
            {
                Vertex* vtx = poly->Vertices[j];

                if (j > 0)
                {
                    if (lastx == vtx->FinalPosition[0] &&
                        lasty == vtx->FinalPosition[1]) continue;
                }

                lastx = vtx->FinalPosition[0];
                lasty = vtx->FinalPosition[1];

                vptr = SetupVertex(poly, j, vtx, vtxattr, rp->TexWord, vptr);

                IndexBuffer[iidx++] = vidx;
                rp->NumIndices++;

                vidx++;
                nout++;
                if (nout >= 2) break;
            }
        }
        else if (poly->NumVertices == 3) // regular triangle
        {
            rp->PrimType = GL_TRIANGLES;

            for (int j = 0; j < 3; j++)
            {
                Vertex* vtx = poly->Vertices[j];

                vptr = SetupVertex(poly, j, vtx, vtxattr, rp->TexWord, vptr);
                vidx++;
            }

            // build a triangle
            IndexBuffer[iidx++] = vidx_first;
            IndexBuffer[iidx++] = vidx - 2;
            IndexBuffer[iidx++] = vidx - 1;
            rp->NumIndices += 3;
        }
        else // quad, pentagon, etc
        {
            rp->PrimType = GL_TRIANGLES;

            if (!BetterPolygons)
            {
                // regular triangle-splitting

                for (u32 j = 0; j < poly->NumVertices; j++)
                {
                    Vertex* vtx = poly->Vertices[j];

                    vptr = SetupVertex(poly, j, vtx, vtxattr, rp->TexWord, vptr);

                    if (j >= 2)
                    {
                        // build a triangle
                        IndexBuffer[iidx++] = vidx_first;
                        IndexBuffer[iidx++] = vidx - 1;
                        IndexBuffer[iidx++] = vidx;
                        rp->NumIndices += 3;
                    }

                    vidx++;
                }
            }
            else
            {
                // attempt at 'better' splitting
                // this doesn't get rid of the error while splitting a bigger polygon into triangles
                // but we can attempt to reduce it

                u32 cX = 0, cY = 0;
                float cZ = 0;
                float cW = 0;

                float cR = 0, cG = 0, cB = 0;
                float cS = 0, cT = 0;

                for (u32 j = 0; j < poly->NumVertices; j++)
                {
                    Vertex* vtx = poly->Vertices[j];

                    cX += vtx->HiresPosition[0];
                    cY += vtx->HiresPosition[1];

                    float fw = (float)poly->FinalW[j] * poly->NumVertices;
                    cW += 1.0f / fw;

                    if (poly->WBuffer) cZ += poly->FinalZ[j] / fw;
                    else               cZ += poly->FinalZ[j];

                    cR += (vtx->FinalColor[0] >> 1) / fw;
                    cG += (vtx->FinalColor[1] >> 1) / fw;
                    cB += (vtx->FinalColor[2] >> 1) / fw;

                    cS += vtx->TexCoords[0] / fw;
                    cT += vtx->TexCoords[1] / fw;
                }

                cX /= poly->NumVertices;
                cY /= poly->NumVertices;

                cW = 1.0f / cW;

                if (poly->WBuffer) cZ *= cW;
                else               cZ /= poly->NumVertices;

                cR *= cW;
                cG *= cW;
                cB *= cW;

                cS *= cW;
                cT *= cW;

                if (WideFrame)
                    cX = WideVertexX((s32)cX);
                else
                    cX = HiresToPos(cX * ScaleFactor);
                if (WideFrameY)
                    cY = WideVertexY((s32)cY);
                else
                    cY = HiresToPos(cY * ScaleFactor);

                u32 w = (u32)cW;

                u32 z, zattr;
                PackDepth((u32)cZ, poly->PreciseDepth, z, zattr);

                // build center vertex
                *vptr++ = cX | (cY << 16);
                *vptr++ = z | (w << 16);

                *vptr++ =  (u32)cR |
                          ((u32)cG << 8) |
                          ((u32)cB << 16) |
                          (alpha << 24);

                *vptr++ = (u16)cS | ((u16)cT << 16);

                // Split TexParam into 2 because some GPUs don't have 32 bit ints. TexPalette only uses 13 bits
                *vptr++ = vtxattr | zattr;
                *vptr++ = rp->TexWord;
                *vptr++ = (poly->TexParam >> 16 ) | (poly->TexPalette << 16);

                vidx++;

                // build the final polygon
                for (u32 j = 0; j < poly->NumVertices; j++)
                {
                    Vertex* vtx = poly->Vertices[j];

                    vptr = SetupVertex(poly, j, vtx, vtxattr, rp->TexWord, vptr);

                    if (j >= 1)
                    {
                        // build a triangle
                        IndexBuffer[iidx++] = vidx_first;
                        IndexBuffer[iidx++] = vidx - 1;
                        IndexBuffer[iidx++] = vidx;
                        rp->NumIndices += 3;
                    }

                    vidx++;
                }

                IndexBuffer[iidx++] = vidx_first;
                IndexBuffer[iidx++] = vidx - 1;
                IndexBuffer[iidx++] = vidx_first + 1;
                rp->NumIndices += 3;
            }
        }

        if (EdgeMark != 0)
            BuildEdges(rp, vidx_first, vidx);

        // GPU::GLSeams bit 1: the ring around the polygon, its own indices drawn after the opaque pass
        rp->NumSkirtIndices = 0;
        rp->SkirtIndicesOffset = sidx;
        if (PosGrow && poly->Type != 1 && GrowsSeams(poly))
        {
            BuildSkirt(rp, vidx - poly->NumVertices, vidx, sidx);
            vptr = &VertexBuffer[vidx * 7];
        }
    }

    // the skirts' indices go after the polygons'
    for (int i = 0; i < npolys; i++)
        polygons[i].SkirtIndicesOffset += iidx;
    memcpy(&IndexBuffer[iidx], SkirtIndexBuffer, sidx * sizeof(u16));
    iidx += sidx;

    NumVertices = vidx;
    NumIndices = iidx;
}

// Sun shadow math in doubles; a matrix is in the DS's order, a row vector times it.
namespace
{
using SunMatrix = std::array<double, 16>;
using SunVector = std::array<double, 4>;

struct SunPoint
{
    double x, y, z;
};

SunPoint operator+(SunPoint a, SunPoint b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
SunPoint operator-(SunPoint a, SunPoint b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
SunPoint operator*(SunPoint a, double k) { return {a.x * k, a.y * k, a.z * k}; }
double Dot(SunPoint a, SunPoint b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
double Length(SunPoint a) { return std::sqrt(Dot(a, a)); }

// [v] scaled to unit length into [out], false when it's too short or not finite
bool Normalize(const std::array<float, 3>& v, std::array<double, 3>& out)
{
    SunPoint p = {v[0], v[1], v[2]};
    double length = Length(p);
    if (!(length > 1e-6) || !std::isfinite(length))
        return false;
    out = {p.x / length, p.y / length, p.z / length};
    return true;
}

SunVector Transform(const SunVector& v, const SunMatrix& m)
{
    SunVector out;
    for (int j = 0; j < 4; j++)
        out[j] = v[0] * m[j] + v[1] * m[4 + j] + v[2] * m[8 + j] + v[3] * m[12 + j];
    return out;
}

// [m]'s inverse by cofactors (the same in either order, as transposing commutes with inverting), false when it has none
bool Invert(const SunMatrix& m, SunMatrix& inv)
{
    inv[0] = m[5]*m[10]*m[15] - m[5]*m[11]*m[14] - m[9]*m[6]*m[15] + m[9]*m[7]*m[14] + m[13]*m[6]*m[11] - m[13]*m[7]*m[10];
    inv[4] = -m[4]*m[10]*m[15] + m[4]*m[11]*m[14] + m[8]*m[6]*m[15] - m[8]*m[7]*m[14] - m[12]*m[6]*m[11] + m[12]*m[7]*m[10];
    inv[8] = m[4]*m[9]*m[15] - m[4]*m[11]*m[13] - m[8]*m[5]*m[15] + m[8]*m[7]*m[13] + m[12]*m[5]*m[11] - m[12]*m[7]*m[9];
    inv[12] = -m[4]*m[9]*m[14] + m[4]*m[10]*m[13] + m[8]*m[5]*m[14] - m[8]*m[6]*m[13] - m[12]*m[5]*m[10] + m[12]*m[6]*m[9];
    inv[1] = -m[1]*m[10]*m[15] + m[1]*m[11]*m[14] + m[9]*m[2]*m[15] - m[9]*m[3]*m[14] - m[13]*m[2]*m[11] + m[13]*m[3]*m[10];
    inv[5] = m[0]*m[10]*m[15] - m[0]*m[11]*m[14] - m[8]*m[2]*m[15] + m[8]*m[3]*m[14] + m[12]*m[2]*m[11] - m[12]*m[3]*m[10];
    inv[9] = -m[0]*m[9]*m[15] + m[0]*m[11]*m[13] + m[8]*m[1]*m[15] - m[8]*m[3]*m[13] - m[12]*m[1]*m[11] + m[12]*m[3]*m[9];
    inv[13] = m[0]*m[9]*m[14] - m[0]*m[10]*m[13] - m[8]*m[1]*m[14] + m[8]*m[2]*m[13] + m[12]*m[1]*m[10] - m[12]*m[2]*m[9];
    inv[2] = m[1]*m[6]*m[15] - m[1]*m[7]*m[14] - m[5]*m[2]*m[15] + m[5]*m[3]*m[14] + m[13]*m[2]*m[7] - m[13]*m[3]*m[6];
    inv[6] = -m[0]*m[6]*m[15] + m[0]*m[7]*m[14] + m[4]*m[2]*m[15] - m[4]*m[3]*m[14] - m[12]*m[2]*m[7] + m[12]*m[3]*m[6];
    inv[10] = m[0]*m[5]*m[15] - m[0]*m[7]*m[13] - m[4]*m[1]*m[15] + m[4]*m[3]*m[13] + m[12]*m[1]*m[7] - m[12]*m[3]*m[5];
    inv[14] = -m[0]*m[5]*m[14] + m[0]*m[6]*m[13] + m[4]*m[1]*m[14] - m[4]*m[2]*m[13] - m[12]*m[1]*m[6] + m[12]*m[2]*m[5];
    inv[3] = -m[1]*m[6]*m[11] + m[1]*m[7]*m[10] + m[5]*m[2]*m[11] - m[5]*m[3]*m[10] - m[9]*m[2]*m[7] + m[9]*m[3]*m[6];
    inv[7] = m[0]*m[6]*m[11] - m[0]*m[7]*m[10] - m[4]*m[2]*m[11] + m[4]*m[3]*m[10] + m[8]*m[2]*m[7] - m[8]*m[3]*m[6];
    inv[11] = -m[0]*m[5]*m[11] + m[0]*m[7]*m[9] + m[4]*m[1]*m[11] - m[4]*m[3]*m[9] - m[8]*m[1]*m[7] + m[8]*m[3]*m[5];
    inv[15] = m[0]*m[5]*m[10] - m[0]*m[6]*m[9] - m[4]*m[1]*m[10] + m[4]*m[2]*m[9] + m[8]*m[1]*m[6] - m[8]*m[2]*m[5];
    double det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
    if (!(std::abs(det) > 1e-12) || !std::isfinite(det))
        return false;
    for (double& v : inv)
        v /= det;
    return true;
}

SunMatrix ToSunMatrix(const s32* proj)
{
    SunMatrix m;
    for (int i = 0; i < 16; i++)
        m[i] = proj[i] / 4096.0;
    return m;
}

// a polygon's 10 vertices, and one more for each of the 5 planes ClipSunShadow cuts it with
constexpr int MaxSunClipVertices = 16;
// the nearest clip w a shadow keeps, in view-space units, which keeps the divisions off 0
constexpr double SunNearW = 0.25;
}

// a shadow vertex on its way: the scene camera's clip position (before WideMelon's squeeze) and the texture coordinates
struct GLRenderer::SunClipVertex
{
    std::array<double, 4> Clip;
    double S, T;
};

// What BuildSunShadows needs for a frame: scene camera, target extent, the sun, and camera inverses.
struct GLRenderer::SunFrame
{
    std::array<double, 16> Proj;
    // left, top, width and height in DS pixels (GPU3D's Viewport 0, 3, 4 and 5), and the raw one
    double Viewport[4];
    const u32* RawViewport;
    // x from and to, y from and to
    double Bounds[4];
    // What undoes WideMelon's squeeze of clip x and y, with the shift's part and the left wing in DS pixels.
    double ViewScaleX, ViewScaleY, ViewShiftX, ViewShiftY, Wing;
    std::array<double, 3> Direction, Up;
    std::array<std::array<double, 16>, GPU3D::MaxSceneCameras> Inverse;
    std::array<bool, GPU3D::MaxSceneCameras> Tried {}, Usable {};

    // Camera [index]'s inverted projection, nullptr unless perspective with the scene camera's viewport.
    const std::array<double, 16>* InverseOf(const GPU3D& gpu3d, u8 index)
    {
        if (index >= gpu3d.RenderCameras.Count)
            return nullptr;
        if (!Tried[index])
        {
            Tried[index] = true;
            const GPU3D::CameraCount& camera = gpu3d.RenderCameras.Cameras[index];
            const bool perspective = camera.Proj[3] != 0 || camera.Proj[7] != 0 || camera.Proj[11] != 0;
            Usable[index] = perspective && !memcmp(camera.Viewport, RawViewport, sizeof(camera.Viewport))
                && Invert(ToSunMatrix(camera.Proj), Inverse[index]);
        }
        return Usable[index] ? &Inverse[index] : nullptr;
    }
};

// False when no sun shadows are drawn: off, no valid camera, no depth wanted, or bad sun or viewport.
bool GLRenderer::PrepareSunFrame(const GPU3D& gpu3d, SunFrame& frame) const
{
    if (!Sun.On || TagCamera == GPU3D::NoSceneCamera || DepthResolveFailed)
        return false;
    if (!Normalize(Sun.Direction, frame.Direction) || !Normalize(Sun.Up, frame.Up))
        return false;
    const GPU3D::SceneCamera& camera = gpu3d.RenderCamera;
    const double x0 = camera.Viewport[0], y0 = camera.Viewport[3], width = camera.Viewport[4], height = camera.Viewport[5];
    if (width <= 0.0 || height <= 0.0)
        return false;
    frame.Proj = ToSunMatrix(camera.Proj);
    frame.Viewport[0] = x0;
    frame.Viewport[1] = y0;
    frame.Viewport[2] = width;
    frame.Viewport[3] = height;
    frame.RawViewport = camera.Viewport;
    // the target in DS pixels, its wings and margin rows outside 0..256 and 0..192, each side as wide as it is
    const int left = TargetLeft(), right = TargetWidth - WideMelon::NativeWidth - left;
    const int top = TargetTop(), bottom = 2 * TargetMargin - top;
    frame.Bounds[0] = (-left - x0) * 2.0 / width - 1.0;
    frame.Bounds[1] = (WideMelon::NativeWidth + right - x0) * 2.0 / width - 1.0;
    frame.Bounds[2] = 1.0 - (WideMelon::NativeHeight + bottom - y0) * 2.0 / height;
    frame.Bounds[3] = 1.0 - (-top - y0) * 2.0 / height;
    frame.ViewScaleX = gpu3d.RenderViewWidth / (double)WideMelon::NativeWidth;
    frame.ViewScaleY = (WideMelon::NativeHeight + 2 * gpu3d.RenderViewMargin) / (double)WideMelon::NativeHeight;
    frame.ViewShiftX = 2 * gpu3d.RenderViewShiftX / (double)WideMelon::NativeWidth;
    frame.ViewShiftY = 2 * gpu3d.RenderViewShiftY / (double)WideMelon::NativeHeight;
    frame.Wing = (gpu3d.RenderViewWidth - WideMelon::NativeWidth) / 2 + gpu3d.RenderViewShiftX;
    return true;
}

// Sutherland-Hodgman against a near plane and the target's sides, in clip space, where the texture coordinates go linearly
int GLRenderer::ClipSunShadow(const SunFrame& frame, const SunClipVertex* in, int n, SunClipVertex* out)
{
    const double* bounds = frame.Bounds;
    // a plane's value at a clip position, inside from 0 up
    auto side = [bounds](int plane, const std::array<double, 4>& c)
    {
        switch (plane)
        {
        case 0: return c[3] - SunNearW;
        case 1: return c[0] - bounds[0] * c[3];
        case 2: return bounds[1] * c[3] - c[0];
        case 3: return c[1] - bounds[2] * c[3];
        default: return bounds[3] * c[3] - c[1];
        }
    };
    auto lerp = [](const SunClipVertex& a, const SunClipVertex& b, double t)
    {
        SunClipVertex v;
        for (int i = 0; i < 4; i++)
            v.Clip[i] = a.Clip[i] + (b.Clip[i] - a.Clip[i]) * t;
        v.S = a.S + (b.S - a.S) * t;
        v.T = a.T + (b.T - a.T) * t;
        return v;
    };
    SunClipVertex work[2][MaxSunClipVertices];
    std::copy_n(in, n, work[0]);
    int cur = 0;
    for (int plane = 0; plane < 5 && n > 0; plane++)
    {
        const SunClipVertex* src = work[cur];
        SunClipVertex* dst = work[cur ^ 1];
        int kept = 0;
        for (int i = 0; i < n; i++)
        {
            const SunClipVertex& p = src[(i + n - 1) % n];
            const SunClipVertex& q = src[i];
            const double fp = side(plane, p.Clip), fq = side(plane, q.Clip);
            if ((fp >= 0.0) != (fq >= 0.0) && kept < MaxSunClipVertices)
                dst[kept++] = lerp(p, q, fp / (fp - fq));
            if (fq >= 0.0 && kept < MaxSunClipVertices)
                dst[kept++] = q;
        }
        n = kept;
        cur ^= 1;
    }
    std::copy_n(work[cur], n, out);
    return n;
}

// Whether the texel at [s], [t] of the texture has alpha above 0, wrapped as the DS does.
static bool SunTexelShows(const GPU& gpu, u32 texparam, s32 s, s32 t)
{
    const s32 width = 8 << ((texparam >> 20) & 0x7), height = 8 << ((texparam >> 23) & 0x7);
    auto wrap = [](s32 c, s32 size, bool repeat, bool flip)
    {
        if (!repeat)
            return std::clamp(c, 0, size - 1);
        if (flip && (c & size))
            return (size - 1) - (c & (size - 1));
        return c & (size - 1);
    };
    s = wrap(s, width, texparam & (1 << 16), texparam & (1 << 18));
    t = wrap(t, height, texparam & (1 << 17), texparam & (1 << 19));
    const u32 base = (texparam & 0xFFFF) << 3;
    const u32 texel = (u32)(t * width + s);
    // palette index 0 is transparent with bit 29
    const bool color0 = !(texparam & (1 << 29));
    switch ((texparam >> 26) & 0x7)
    {
    case 1: return (gpu.ReadVRAMFlat_Texture<u8>(base + texel) >> 5) != 0;
    case 2: return color0 || ((gpu.ReadVRAMFlat_Texture<u8>(base + (texel >> 2)) >> ((s & 0x3) << 1)) & 0x3) != 0;
    case 3: return color0 || ((gpu.ReadVRAMFlat_Texture<u8>(base + (texel >> 1)) >> ((s & 0x1) << 2)) & 0xF) != 0;
    case 4: return color0 || gpu.ReadVRAMFlat_Texture<u8>(base + texel) != 0;
    case 5:
    {
        // 4x4 blocks: index 3 is transparent in the block modes 0 and 1, and slot 1 reads as index 0
        const u32 addr = (base + (t & 0x3FC) * (width >> 2) + (s & 0x3FC) + (t & 0x3)) & 0x7FFFF;
        if (addr >= 0x20000 && addr < 0x40000)
            return true;
        const u32 slot1 = 0x20000 + ((addr & 0x1FFFC) >> 1) + (addr >= 0x40000 ? 0x10000 : 0);
        const u32 index = (gpu.ReadVRAMFlat_Texture<u8>(addr) >> ((s & 0x3) << 1)) & 0x3;
        return index != 3 || (gpu.ReadVRAMFlat_Texture<u16>(slot1) >> 14) >= 2;
    }
    case 6: return (gpu.ReadVRAMFlat_Texture<u8>(base + texel) >> 3) != 0;
    case 7: return (gpu.ReadVRAMFlat_Texture<u16>(base + (texel << 1)) & 0x8000) != 0;
    default: return true;
    }
}

// How far up from its bottom edge the polygon's lowest visible texel row is; 0 when the texture does not decide.
static double SunFeetHeight(const GPU& gpu, const Polygon* poly, const double* along, const double* height, int a, int n)
{
    const u32 texparam = poly->TexParam;
    if (!(gpu.GPU3D.RenderDispCnt & 1) || ((texparam >> 26) & 0x7) == 0 || ((poly->Attr >> 4) & 0x3) == 1)
        return 0.0;
    // The texture coordinates as an affine function of a place in the plane.
    const int b = (a + 1) % n;
    int c = a;
    for (int i = 0; i < n; i++)
        if (height[i] > height[c])
            c = i;
    if (!(height[c] > 1e-6) || !(along[b] > 1e-6))
        return 0.0;
    const s16* t0 = poly->Vertices[a]->TexCoords;
    const s16* tb = poly->Vertices[b]->TexCoords;
    const s16* tc = poly->Vertices[c]->TexCoords;
    const double us = (tb[0] - t0[0]) / along[b], ut = (tb[1] - t0[1]) / along[b];
    const double vs = (tc[0] - t0[0] - along[c] * us) / height[c], vt = (tc[1] - t0[1] - along[c] * ut) / height[c];
    // a texel's size up and along the plane
    const double rowHeight = 16.0 / std::hypot(vs, vt), texelWidth = 16.0 / std::hypot(us, ut);
    if (!std::isfinite(rowHeight) || !std::isfinite(texelWidth) || height[c] / rowHeight > 256.0)
        return 0.0;
    // A DS-clipped polygon may hide the feet, so its rows are checked across the whole texture.
    bool clipped = false;
    for (int i = 0; i < n; i++)
        clipped = clipped || poly->Vertices[i]->Clipped;
    const double size[2] = {(double)(8 << ((texparam >> 20) & 0x7)) * 16.0, (double)(8 << ((texparam >> 23) & 0x7)) * 16.0};
    int budget = 2 * 64 * 64;
    for (int row = 0; (row + 0.5) * rowHeight < height[c]; row++)
    {
        const double h = (row + 0.5) * rowHeight;
        // the polygon's extent along the edge at this height, or the texture's
        double from = INFINITY, to = -INFINITY;
        if (clipped)
        {
            from = -INFINITY;
            to = INFINITY;
            const double at[2] = {t0[0] + h * vs, t0[1] + h * vt}, slope[2] = {us, ut};
            for (int k = 0; k < 2; k++)
            {
                if (std::abs(slope[k]) > 1e-9)
                {
                    const double x0 = -at[k] / slope[k], x1 = (size[k] - at[k]) / slope[k];
                    from = std::max(from, std::min(x0, x1));
                    to = std::min(to, std::max(x0, x1));
                }
                else if (at[k] < 0.0 || at[k] >= size[k])
                    to = -INFINITY;
            }
        }
        else
        {
            for (int i = 0; i < n; i++)
            {
                const int j = (i + 1) % n;
                if ((height[i] - h) * (height[j] - h) > 0.0 || height[i] == height[j])
                    continue;
                const double x = along[i] + (along[j] - along[i]) * (h - height[i]) / (height[j] - height[i]);
                from = std::min(from, x);
                to = std::max(to, x);
            }
        }
        // two looks a texel across it, so none is skipped, up to a budget for the whole scan (a 64 x 64 sprite's worth)
        const double span = to - from;
        const int samples = span > 0.0 && span < texelWidth * 1024.0 ? std::max((int)std::ceil(span / texelWidth * 2.0), 1) : 0;
        budget -= samples;
        if (budget < 0)
            return 0.0;
        for (int k = 0; k < samples; k++)
        {
            const double x = from + (k + 0.5) * span / samples;
            const double s = t0[0] + x * us + h * vs, t = t0[1] + x * ut + h * vt;
            if (SunTexelShows(gpu, texparam, (s32)std::floor(s / 16.0), (s32)std::floor(t / 16.0)))
                return row * rowHeight;
        }
    }
    return 0.0;
}

// A polygon's sun shadow: stood upright on its feet, flattened along the sun, projected with the scene camera.
int GLRenderer::SunShadowPolygon(const SunFrame& frame, const GPU& gpu, const Polygon* poly, const std::array<double, 16>& inverse,
                                 SunClipVertex* out)
{
    const int n = (int)poly->NumVertices;
    SunPoint view[10];
    // how far down the screen each is, -y / w
    double down[10];
    for (int i = 0; i < n; i++)
    {
        const Vertex* vtx = poly->Vertices[i];
        if (vtx->Position[3] <= 0)
            return 0;
        const double w = vtx->Position[3];
        const SunVector clip = {vtx->Position[0] * frame.ViewScaleX - w * frame.ViewShiftX, vtx->Position[1] * frame.ViewScaleY + w * frame.ViewShiftY,
                                (double)vtx->Position[2], w};
        const SunVector v = Transform(clip, inverse);
        if (!(std::abs(v[3]) > 1e-9))
            return 0;
        view[i] = {v[0] / v[3], v[1] / v[3], v[2] / v[3]};
        down[i] = -clip[1] / clip[3];
    }
    int a = 0;
    for (int i = 1; i < n; i++)
        if (down[i] + down[(i + 1) % n] > down[a] + down[(a + 1) % n])
            a = i;
    const SunPoint base = view[a];
    SunPoint edge = view[(a + 1) % n] - base;
    const double edgeLength = Length(edge);
    if (!(edgeLength > 1e-6))
        return 0;
    edge = edge * (1.0 / edgeLength);
    // The polygon's own up and each vertex's place along the base edge and up from it.
    SunPoint across = {0.0, 0.0, 0.0};
    double farthest = 0.0;
    for (int i = 0; i < n; i++)
    {
        const SunPoint rel = view[i] - base;
        const SunPoint perpendicular = rel - edge * Dot(rel, edge);
        const double distance = Length(perpendicular);
        if (distance > farthest)
        {
            farthest = distance;
            across = perpendicular * (1.0 / distance);
        }
    }
    if (!(farthest > 1e-6))
        return 0;
    double along[10], height[10];
    for (int i = 0; i < n; i++)
    {
        along[i] = Dot(view[i] - base, edge);
        height[i] = Dot(view[i] - base, across);
    }
    // it turns about its feet, the lowest row of its texture that shows, which a sprite can have transparent rows below
    const double feet = SunFeetHeight(gpu, poly, along, height, a, n);
    const SunPoint pivot = base + across * feet;
    // upright: up made square to the edge, which is the ground's normal too, so the ground holds the feet
    const SunPoint up = {frame.Up[0], frame.Up[1], frame.Up[2]};
    SunPoint upright = up - edge * Dot(up, edge);
    const double uprightLength = Length(upright);
    if (!(uprightLength > 1e-3))
        return 0;
    upright = upright * (1.0 / uprightLength);
    // a sun this low would throw a shadow over 20 times as long as what casts it
    const SunPoint direction = {frame.Direction[0], frame.Direction[1], frame.Direction[2]};
    const double rise = Dot(direction, upright);
    if (!(rise > 0.05))
        return 0;
    // where the shadow of a point stood upright this high above the ground falls, per unit of height
    const SunPoint fall = upright - direction * (1.0 / rise);
    SunClipVertex shadow[10];
    for (int i = 0; i < n; i++)
    {
        const SunPoint ground = pivot + edge * along[i] + fall * (height[i] - feet);
        shadow[i].Clip = Transform({ground.x, ground.y, ground.z, 1.0}, frame.Proj);
        shadow[i].S = poly->Vertices[i]->TexCoords[0];
        shadow[i].T = poly->Vertices[i]->TexCoords[1];
    }
    return ClipSunShadow(frame, shadow, n, out);
}

// Pack a clipped sun shadow's vertices with VtxAttr_SunShadow, which makes attr A 0.5.
u32* GLRenderer::SetupSunVertices(const SunFrame& frame, const RendererPolygon* rp, const SunClipVertex* shadow, int n, u32* vptr) const
{
    const Polygon* poly = rp->PolyData;
    // w only steers the perspective-correct interpolation, so it's scaled to fill the 16 bits the vertex has for it
    double maxw = 0.0;
    for (int i = 0; i < n; i++)
        maxw = std::max(maxw, shadow[i].Clip[3]);
    const u32 vtxattr = (poly->Attr & 0x1F00C8F0) | (poly->FacingView ? (1 << 8) : 0) | VtxAttr_SunShadow;
    const Vertex* first = poly->Vertices[0];
    const u32 color = (first->FinalColor[0] >> 1) | ((first->FinalColor[1] >> 1) << 8) | ((first->FinalColor[2] >> 1) << 16)
                      | (((poly->Attr >> 16) & 0x1F) << 24);
    for (int i = 0; i < n; i++)
    {
        const SunClipVertex& v = shadow[i];
        const double w = v.Clip[3];
        // DS pixels, then the hi-res position GPU3D::SubmitPolygon would give them, on a frame built for a wide view or a margin too
        const double dsx = frame.Viewport[0] + (v.Clip[0] / w + 1.0) * 0.5 * frame.Viewport[2];
        const double dsy = frame.Viewport[1] + (1.0 - v.Clip[1] / w) * 0.5 * frame.Viewport[3];
        const s32 hiresx = std::max((s32)std::lround((dsx + frame.Wing) * 16.0), 0);
        const s32 hiresy = std::max((s32)std::lround((dsy + FrameTop) * 16.0), 0);
        const u32 x = WideFrame ? WideVertexX(hiresx) : HiresToPos(hiresx * ScaleFactor);
        const u32 y = WideFrameY ? WideVertexY(hiresy) : HiresToPos(hiresy * ScaleFactor);
        const u32 depth = (u32)std::clamp(std::round(v.Clip[2] / w * 8388608.0 + 0x7FFE00), 0.0, (double)0xFFFFFF);
        u32 z, zattr;
        PackDepth(depth, true, z, zattr);
        const u32 w16 = (u32)std::clamp(std::round(w / maxw * 65535.0), 1.0, 65535.0);
        const s16 s = (s16)std::clamp(std::round(v.S), -32768.0, 32767.0);
        const s16 t = (s16)std::clamp(std::round(v.T), -32768.0, 32767.0);

        *vptr++ = std::min(x, 0xFFFFu) | (std::min(y, 0xFFFFu) << 16);
        *vptr++ = z | (w16 << 16);
        *vptr++ = color;
        *vptr++ = (u16)s | ((u32)(u16)t << 16);
        *vptr++ = vtxattr | zattr;
        *vptr++ = rp->TexWord;
        *vptr++ = (poly->TexParam >> 16) | (poly->TexPalette << 16);
    }
    return vptr;
}

// the sun shadows of the frame's polygons (SunShadow), after BuildPolygons' vertices and indices, while there's room for them
void GLRenderer::BuildSunShadows(const GPU& gpu, int npolys)
{
    const GPU3D& gpu3d = gpu.GPU3D;
    NumSunShadows = 0;
    SunFrame frame;
    if (!PrepareSunFrame(gpu3d, frame))
        return;

    u32* vptr = &VertexBuffer[NumVertices * 7];
    u32 vidx = NumVertices, iidx = NumIndices;
    for (int i = 0; i < npolys; i++)
    {
        const RendererPolygon* rp = &PolygonList[i];
        const Polygon* poly = rp->PolyData;
        // the ones TagCamera tags, where they write depth, but the UI textures', which are 2D to the effects
        if (rp->Ui || poly->Camera == TagCamera || poly->IsShadowMask || poly->IsShadow || poly->Type == 1)
            continue;
        const bool opaque = !poly->Translucent || (poly->Attr & 0x001F0000) == 0x001F0000;
        const bool trans = poly->Translucent && (poly->Attr & (1 << 11));
        if (!opaque && !trans)
            continue;
        const std::array<double, 16>* inverse = frame.InverseOf(gpu3d, poly->Camera);
        if (!inverse)
            continue;
        SunClipVertex shadow[MaxSunClipVertices];
        const int n = SunShadowPolygon(frame, gpu, poly, *inverse, shadow);
        const u32 indices = n >= 3 ? (u32)(n - 2) * 3 : 0;
        if (!indices || vidx + n > MaxGLVertices || iidx + indices > std::size(IndexBuffer))
            continue;

        vptr = SetupSunVertices(frame, rp, shadow, n, vptr);
        SunShadowList[NumSunShadows++] = {iidx, indices, PolyFull(rp), opaque, trans};
        for (int j = 1; j + 1 < n; j++)
        {
            IndexBuffer[iidx++] = vidx;
            IndexBuffer[iidx++] = vidx + j;
            IndexBuffer[iidx++] = vidx + j + 1;
        }
        vidx += n;
    }
    NumVertices = vidx;
    NumIndices = iidx;
}

// Draw sun shadows into attr A only, after the scene and before the depth resolve, keeping other-camera tags.
void GLRenderer::DrawSunShadows()
{
    glBindVertexArray(VertexArrayID);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_BLEND);
    glBlendEquationSeparatei(1, GL_FUNC_ADD, GL_MAX);
    glColorMaski(0, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_TRUE);
    glDepthFunc(GL_LEQUAL);
    glDepthMask(GL_FALSE);
    // the edge and fog passes used their own programs without telling UseRenderShader's cache
    CurShaderID = -1;
    CurRenderMode = -1;

    for (int mode : {(int)RenderMode_Opaque, (int)RenderMode_Translucent})
    {
        auto drawn = [this, mode](int i)
        {
            return mode == RenderMode_Opaque ? SunShadowList[i].Opaque : SunShadowList[i].Trans;
        };
        for (int i = 0; i < NumSunShadows; )
        {
            if (!drawn(i)) { i++; continue; }
            // a run of shadows with the same program, whose indices follow one another
            const SunShadow& first = SunShadowList[i];
            u32 count = 0;
            for (; i < NumSunShadows && drawn(i) && SunShadowList[i].Full == first.Full; i++)
                count += SunShadowList[i].NumIndices;

            const int id = first.Full ? FullShader : 0;
            if (!RenderShader[id])
                continue;
            if (CurShaderID != id)
            {
                glUseProgram(RenderShader[id]);
                CurShaderID = id;
                CurRenderMode = -1;
            }
            if (CurRenderMode != mode)
            {
                glUniform1i(RenderModeULoc[id], mode);
                CurRenderMode = mode;
            }
            SetDepthBias(-SunShadowDepthBias);
            glDrawElements(GL_TRIANGLES, count, GL_UNSIGNED_SHORT, (void*)(uintptr_t)(first.IndicesOffset * 2));
        }
    }

    glBlendEquationSeparatei(1, GL_FUNC_ADD, GL_FUNC_ADD);
    glEnable(GL_STENCIL_TEST);
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
}

// GLSeams bit 1: polygons that get a skirt are solid opaque ones: not translucent, wireframe, shadow or depth-equal.
bool GLRenderer::GrowsSeams(const Polygon* poly)
{
    u32 alpha = (poly->Attr >> 16) & 0x1F;
    return !poly->Translucent && alpha != 0 && !poly->IsShadow && !poly->IsShadowMask && !poly->Degenerate
        && !(poly->Attr & (1<<14)) && poly->NumVertices >= 3;
}

// rounded to the nearest, halves away from 0, without a libm call (these are small)
static inline s32 RoundToInt(double v)
{
    return v >= 0 ? (s32)(v + 0.5) : -(s32)(0.5 - v);
}

void GLRenderer::BuildSkirt(RendererPolygon* rp, u32 rim, u32& vidx, u32& sidx)
{
    const Polygon* poly = rp->PolyData;
    const u32 n = poly->NumVertices;
    if (vidx + n > MaxGLVertices || sidx + 6 * n > MaxSkirtIndices)
        return;

    const double scale = 1 << PosFrac;
    const double invScale = 1.0 / scale;
    const double dist = ScaleFactor > 1 ? 1.0 : 0.5;

    double px[10], py[10];
    for (u32 j = 0; j < n; j++)
    {
        u32 pos = VertexBuffer[(rim + j) * 7];
        px[j] = (pos & 0xFFFF) * invScale;
        py[j] = (pos >> 16) * invScale;
    }

    double area = 0;
    for (u32 j = 0; j < n; j++)
    {
        u32 k = (j + 1 == n) ? 0 : j + 1;
        area += px[j] * py[k] - px[k] * py[j];
    }
    if (std::abs(area) < 1.0 / 64)
        return;
    const double sign = area > 0 ? 1.0 : -1.0;

    // the outward unit normal of edge j (vertex j to j+1), none for an edge without length
    double ex[10], ey[10];
    bool has[10];
    bool allHas = true;
    for (u32 j = 0; j < n; j++)
    {
        u32 k = (j + 1 == n) ? 0 : j + 1;
        double dx = px[k] - px[j], dy = py[k] - py[j];
        double len = std::sqrt(dx * dx + dy * dy);
        has[j] = len > 1.0 / 1024;
        allHas &= has[j];
        if (has[j])
        {
            double invLen = sign / len;
            ex[j] = dy * invLen;
            ey[j] = -dx * invLen;
        }
    }

    // what's extrapolated: 1/W, color, texcoords and depth over W, where GL interpolates perspective-correct (all but Z depth)
    const bool wbuf = poly->WBuffer;
    enum { Q, R, G, B, S, T, Z, NumAttr };
    double attr[10][NumAttr];

    if (poly->FinalW[0] <= 0)
        return;
    const Vertex* vtx0 = poly->Vertices[0];
    s32 minW = poly->FinalW[0], maxW = minW;
    s32 minR = vtx0->FinalColor[0] >> 1, maxR = minR;
    s32 minG = vtx0->FinalColor[1] >> 1, maxG = minG;
    s32 minB = vtx0->FinalColor[2] >> 1, maxB = minB;
    s32 minS = vtx0->TexCoords[0], maxS = minS;
    s32 minT = vtx0->TexCoords[1], maxT = minT;
    s32 minZ = poly->FinalZ[0], maxZ = minZ;
    {
        double q = 1.0 / minW;
        attr[0][Q] = q;
        attr[0][R] = minR * q;
        attr[0][G] = minG * q;
        attr[0][B] = minB * q;
        attr[0][S] = minS * q;
        attr[0][T] = minT * q;
        attr[0][Z] = wbuf ? minZ * q : (double)minZ;
    }
    for (u32 j = 1; j < n; j++)
    {
        const Vertex* vtx = poly->Vertices[j];
        const s32 fw = poly->FinalW[j];
        if (fw <= 0)
            return;
        const s32 r = vtx->FinalColor[0] >> 1;
        const s32 g = vtx->FinalColor[1] >> 1;
        const s32 b = vtx->FinalColor[2] >> 1;
        const s32 s = vtx->TexCoords[0];
        const s32 t = vtx->TexCoords[1];
        const s32 fz = poly->FinalZ[j];

        double q = 1.0 / fw;
        attr[j][Q] = q;
        attr[j][R] = r * q;
        attr[j][G] = g * q;
        attr[j][B] = b * q;
        attr[j][S] = s * q;
        attr[j][T] = t * q;
        attr[j][Z] = wbuf ? fz * q : (double)fz;

        minW = std::min(minW, fw); maxW = std::max(maxW, fw);
        minR = std::min(minR, r);  maxR = std::max(maxR, r);
        minG = std::min(minG, g);  maxG = std::max(maxG, g);
        minB = std::min(minB, b);  maxB = std::max(maxB, b);
        minS = std::min(minS, s);  maxS = std::max(maxS, s);
        minT = std::min(minT, t);  maxT = std::max(maxT, t);
        minZ = std::min(minZ, fz); maxZ = std::max(maxZ, fz);
    }
    double lo[NumAttr] = {(double)minW, (double)minR, (double)minG, (double)minB, (double)minS, (double)minT, (double)minZ};
    double hi[NumAttr] = {(double)maxW, (double)maxR, (double)maxG, (double)maxB, (double)maxS, (double)maxT, (double)maxZ};
    // W and depth may go past the polygon's range, by up to its own span
    for (int a : {(int)Q, (int)Z})
    {
        double span = hi[a] - lo[a];
        lo[a] -= span;
        hi[a] += span;
    }
    lo[Q] = std::max(lo[Q], 1.0);
    hi[Q] = std::min(hi[Q], 65535.0);
    lo[Z] = std::max(lo[Z], 0.0);
    hi[Z] = std::min(hi[Z], (double)0xFFFFFF);
    for (int a : {(int)S, (int)T})
    {
        if (hi[a] - lo[a] >= 2)
        {
            lo[a] += 1;
            hi[a] -= 1;
        }
        else
            lo[a] = hi[a] = std::floor((lo[a] + hi[a]) / 2);
    }

    const bool edgeMark = EdgeMark != 0;
    const bool edgeLines = EdgeMark == 1 && EdgeSet == EdgeLineShader;
    const bool edgeBox = edgeMark && (EdgeFast & 1);
    const u32 outer = vidx;
    for (u32 j = 0; j < n; j++)
    {
        // the outer corner starts as a copy of the rim vertex: the polygon's words, its edge info
        u32* v = &VertexBuffer[(outer + j) * 7];
        memcpy(v, &VertexBuffer[(rim + j) * 7], 7 * sizeof(u32));
        if (edgeMark)
            EdgeInfoBuffer[outer + j] = EdgeInfoBuffer[rim + j];
        if (edgeLines)
            memcpy(&EdgeLineBuffer[(outer + j) * 12], &EdgeLineBuffer[(rim + j) * 12], 12 * sizeof(float));

        // the edges into and out of this corner, past any without length
        int ea = -1, eb = -1;
        u32 p2;
        if (allHas)
        {
            ea = (j == 0) ? (int)(n - 1) : (int)(j - 1);
            eb = (int)j;
            p2 = (j + 1 == n) ? 0 : j + 1;
        }
        else
        {
            u32 i = (j == 0) ? n - 1 : j - 1;
            for (u32 t = 0; t < n; t++)
            {
                if (has[i]) { ea = (int)i; break; }
                i = (i == 0) ? n - 1 : i - 1;
            }
            i = j;
            for (u32 t = 0; t < n; t++)
            {
                if (has[i]) { eb = (int)i; break; }
                i = (i + 1 == n) ? 0 : i + 1;
            }
            if (ea < 0 || eb < 0 || ea == eb)
                continue;
            p2 = ((u32)eb + 1 == n) ? 0 : (u32)eb + 1;
        }

        double mx = ex[ea] + ex[eb], my = ey[ea] + ey[eb];
        double denom = 1.0 + ex[ea] * ex[eb] + ey[ea] * ey[eb];
        double ox, oy;
        if (denom >= 0.5)
        {
            // where the two moved edges meet, at most twice the distance out
            double s = dist / denom;
            ox = mx * s;
            oy = my * s;
        }
        else
        {
            double ml = std::sqrt(mx * mx + my * my);
            if (ml < 1.0 / 1024)
                continue;
            double s = (2.0 * dist) / ml;
            ox = mx * s;
            oy = my * s;
        }

        u32 nx = (u32)std::clamp(RoundToInt((px[j] + ox) * scale), 0, 0xFFFF);
        u32 ny = (u32)std::clamp(RoundToInt((py[j] + oy) * scale), 0, 0xFFFF);
        ox = nx * invScale - px[j];
        oy = ny * invScale - py[j];
        v[0] = nx | (ny << 16);
        // GPU::GLEdgeFast bit 0's box takes the skirt in too
        if (edgeBox)
        {
            s32 x = nx >> PosFrac, y = ny >> PosFrac;
            OpaqueBox[0] = std::min(OpaqueBox[0], x - 1);
            OpaqueBox[1] = std::min(OpaqueBox[1], y - 1);
            OpaqueBox[2] = std::max(OpaqueBox[2], x + 2);
            OpaqueBox[3] = std::max(OpaqueBox[3], y + 2);
        }

        // the plane of this corner's triangle with the vertices the two edges lead to
        u32 p1 = (u32)ea;
        double x1 = px[p1] - px[j], y1 = py[p1] - py[j];
        double x2 = px[p2] - px[j], y2 = py[p2] - py[j];
        double det = x1 * y2 - x2 * y1;
        if (std::abs(det) < 0.25)
            continue;

        // f(corner + o) = f0 + grad . o, the gradient from the two edges: (f1 - f0) c1 + (f2 - f0) c2
        double invDet = 1.0 / det;
        double c1 = (y2 * ox - x2 * oy) * invDet, c2 = (x1 * oy - y1 * ox) * invDet;
        double out[NumAttr];
        for (int a = 0; a < NumAttr; a++)
        {
            double f0 = attr[j][a];
            out[a] = f0 + (attr[p1][a] - f0) * c1 + (attr[p2][a] - f0) * c2;
        }
        if (out[Q] <= 0)
            continue;
        double w = 1.0 / out[Q];
        for (int a = R; a <= T; a++)
            out[a] *= w;
        if (wbuf)
            out[Z] *= w;
        w = std::clamp(w, lo[Q], hi[Q]);
        for (int a = R; a < NumAttr; a++)
            out[a] = std::clamp(out[a], lo[a], hi[a]);

        u32 z, zattr;
        PackDepth((u32)RoundToInt(out[Z]), poly->PreciseDepth, z, zattr);
        v[1] = z | ((u32)RoundToInt(w) << 16);
        v[2] = (v[2] & 0xFF000000) | (u32)RoundToInt(out[R]) | ((u32)RoundToInt(out[G]) << 8) | ((u32)RoundToInt(out[B]) << 16);
        v[3] = (u16)(s16)RoundToInt(out[S]) | ((u32)(u16)(s16)RoundToInt(out[T]) << 16);
        v[4] = (v[4] & ~((0xFFu << 16) | 0xFu)) | zattr;
    }
    vidx += n;

    // two triangles an edge, rim j and j+1 to their outer corners
    for (u32 j = 0; j < n; j++)
    {
        if (!has[j])
            continue;
        u32 k = (j + 1 == n) ? 0 : j + 1;
        SkirtIndexBuffer[sidx++] = rim + j;
        SkirtIndexBuffer[sidx++] = rim + k;
        SkirtIndexBuffer[sidx++] = outer + k;
        SkirtIndexBuffer[sidx++] = rim + j;
        SkirtIndexBuffer[sidx++] = outer + k;
        SkirtIndexBuffer[sidx++] = outer + j;
        rp->NumSkirtIndices += 6;
    }
}

// Edge flags: a fragment is flagged when a neighbor one DS pixel away is outside an edge half plane, like software.
void GLRenderer::BuildEdges(const RendererPolygon* rp, u32 vidxFirst, u32 vidxEnd)
{
    const Polygon* poly = rp->PolyData;
    u32 info = 0;

    bool opaqueDraw = !poly->IsShadowMask
        && (!poly->Translucent || (poly->Attr & 0x001F0000) == 0x001F0000);
    // GLEdgeFast bit 0: where the edge pass can find flags, around the vertices of opaque draws.
    if (opaqueDraw && (EdgeFast & 1))
    {
        // (vertex positions are in 1/(1 << PosFrac) target pixels, GPU::GLSeams)
        s32 round = (1 << PosFrac) - 1;
        for (u32 v = vidxFirst; v < vidxEnd; v++)
        {
            u32 pos = VertexBuffer[v * 7];
            s32 x = pos & 0xFFFF, y = pos >> 16;
            OpaqueBox[0] = std::min(OpaqueBox[0], (x >> PosFrac) - 1);
            OpaqueBox[1] = std::min(OpaqueBox[1], (y >> PosFrac) - 1);
            OpaqueBox[2] = std::max(OpaqueBox[2], ((x + round) >> PosFrac) + 1);
            OpaqueBox[3] = std::max(OpaqueBox[3], ((y + round) >> PosFrac) + 1);
        }
    }
    // GPU::GLEdgeMark 2: every opaque fragment is flagged
    if (EdgeMark == 1 && opaqueDraw && poly->Type != 1 && NumEdges + poly->NumVertices <= MaxEdges)
    {
        u32 n = poly->NumVertices;
        // BetterPolygons' centre vertex comes first, before the rim
        u32 rim = vidxEnd - n;
        // in target pixels: the positions are in 1/(1 << PosFrac) of them (GPU::GLSeams)
        double unit = 1.0 / (1 << PosFrac);
        double x[10], y[10];
        for (u32 j = 0; j < n; j++)
        {
            u32 pos = VertexBuffer[(rim + j) * 7];
            x[j] = (pos & 0xFFFF) * unit;
            y[j] = (pos >> 16) * unit;
        }

        double area = 0;
        for (u32 j = 0; j < n; j++)
        {
            u32 k = (j + 1 == n) ? 0 : j + 1;
            area += x[j] * y[k] - x[k] * y[j];
        }

        if (area != 0)
        {
            double sign = area > 0 ? 1.0 : -1.0;
            u32 first = NumEdges;
            // GLEdgeFast bit 1: polygons with up to 4 edges carry them per vertex (EdgeLineBuffer), not in EdgeTex.
            bool lines = EdgeSet == EdgeLineShader;
            float line[12] {};
            u32 numLines = 0;
            for (u32 j = 0; j < n; j++)
            {
                u32 k = (j + 1 == n) ? 0 : j + 1;
                double dx = x[k] - x[j], dy = y[k] - y[j];
                double len = std::sqrt(dx * dx + dy * dy);
                if (len == 0.0) continue;

                // the inward normal: left of each edge when the area is positive
                double nx = -dy * sign / len, ny = dx * sign / len;
                double reach = ScaleFactor * std::max(std::abs(nx), std::abs(ny)) + 1.0 / 64;
                float e0 = (float)nx, e1 = (float)ny, e2 = (float)(-(nx * x[j] + ny * y[j]) - reach);
                if (lines && numLines < 4)
                {
                    line[numLines * 3 + 0] = e0;
                    line[numLines * 3 + 1] = e1;
                    line[numLines * 3 + 2] = e2;
                }
                numLines++;
                float* e = &EdgeData[NumEdges * 4];
                e[0] = e0;
                e[1] = e1;
                e[2] = e2;
                e[3] = 0.0f;
                NumEdges++;
            }
            if (lines && numLines > 0 && numLines <= 4)
            {
                // not in EdgeTex after all
                NumEdges = first;
                info = numLines << 16;
                for (u32 v = vidxFirst; v < vidxEnd; v++)
                    memcpy(&EdgeLineBuffer[v * 12], line, sizeof(line));
            }
            else if (NumEdges > first)
                info = first | ((NumEdges - first) << 16);
        }
    }

    for (u32 v = vidxFirst; v < vidxEnd; v++)
        EdgeInfoBuffer[v] = info;
}

int GLRenderer::RenderSinglePolygon(int i) const
{
    const RendererPolygon* rp = &PolygonList[i];

    glDrawElements(rp->PrimType, rp->NumIndices, GL_UNSIGNED_SHORT, (void*)(uintptr_t)(rp->IndicesOffset * 2));

    return 1;
}

int GLRenderer::RenderPolygonBatch(int i) const
{
    const RendererPolygon* rp = &PolygonList[i];
    GLuint primtype = rp->PrimType;
    u32 key = rp->RenderKey;
    int numpolys = 0;
    u32 numindices = 0;

    for (int iend = i; iend < NumFinalPolys; iend++)
    {
        const RendererPolygon* cur_rp = &PolygonList[iend];
        if (cur_rp->PrimType != primtype) break;
        if (cur_rp->RenderKey != key) break;

        numpolys++;
        numindices += cur_rp->NumIndices;
    }

    glDrawElements(primtype, numindices, GL_UNSIGNED_SHORT, (void*)(uintptr_t)(rp->IndicesOffset * 2));
    return numpolys;
}

// GLSeams bit 1: skirts of polygons RenderPolygonBatch draws together, in the same index order.
int GLRenderer::RenderSkirtBatch(int i) const
{
    const RendererPolygon* rp = &PolygonList[i];
    GLuint primtype = rp->PrimType;
    u32 key = rp->RenderKey;
    int numpolys = 0;
    u32 numindices = 0;

    for (int iend = i; iend < NumFinalPolys; iend++)
    {
        const RendererPolygon* cur_rp = &PolygonList[iend];
        if (cur_rp->PrimType != primtype) break;
        if (cur_rp->RenderKey != key) break;

        numpolys++;
        numindices += cur_rp->NumSkirtIndices;
    }

    if (numindices)
        glDrawElements(GL_TRIANGLES, numindices, GL_UNSIGNED_SHORT, (void*)(uintptr_t)(rp->SkirtIndicesOffset * 2));
    return numpolys;
}

// the lines the software renderer draws a polygon on (see SoftRenderer::RenderScanline)
static void GetPolygonLines(const Polygon* polygon, int& ytop, int& ybottom)
{
    ytop = std::max(polygon->YTop, 0);
    ybottom = std::min((polygon->YBottom == polygon->YTop) ? polygon->YTop + 1 : polygon->YBottom, 192);
}

void GLRenderer::ClearShadowMaskLines(const Polygon* polygon, const bool* lastWasMask) const
{
    // Clear stencil on the polygon's lines unless the last polygon was a mask; glGet is avoided as it can stall threaded drivers.
    int ytop, ybottom;
    GetPolygonLines(polygon, ytop, ybottom);

    bool scissorOn = false;

    for (int y = ytop; y < ybottom; )
    {
        if (lastWasMask[y]) { y++; continue; }

        int yend = y + 1;
        while (yend < ybottom && !lastWasMask[yend]) yend++;

        if (!scissorOn)
        {
            glEnable(GL_SCISSOR_TEST);
            scissorOn = true;
        }

        // with a margin the lines are the squeezed frame's, stretched over the target (TargetRow)
        int row0 = TargetRow(y), row1 = TargetRow(yend);
        glScissor(0, row0, ScreenW, row1 - row0);
        glClear(GL_STENCIL_BUFFER_BIT);

        y = yend;
    }

    if (scissorOn) glDisable(GL_SCISSOR_TEST);
}

void GLRenderer::SetDepthBias(float bias)
{
    // The passes share the bias, so every draw sets it instead of relying on a resting 0.
    if (DepthBias[CurShaderID] == bias) return;
    glUniform1f(DepthBiasLoc[CurShaderID], bias);
    DepthBias[CurShaderID] = bias;
}

void GLRenderer::SetPolygonDepthBias(u32 polyattr)
{
    // Depth-equal polygons use GL_LEQUAL moved forward by the DS test margin (+-0x200 Z, +-0xFF W); depth writes are slightly nearer.
    float bias = 0.0f;
    if (EqualDepthMargin && (polyattr & (1<<14)))
        bias = ((CurShaderID % FullShader) & 1) ? -255.0f : -512.0f; // bit 0 of the index is W-buffering, twins too

    SetDepthBias(bias);
}

// GLTransSkip bit 1: AlphaClass_* of each A3I5 or A5I3 texel byte; 31 passes the opaque discard, 1-30 the translucent draw, 0 neither.
struct TexelAlphaTables
{
    u8 Class[2][256];

    TexelAlphaTables()
    {
        for (int b = 0; b < 256; b++)
        {
            int a3i5 = ((b & 0xE0) >> 3) + ((b & 0xE0) >> 6);
            int a5i3 = (b & 0xF8) >> 3;
            int alpha[2] = { a3i5, a5i3 };
            for (int t = 0; t < 2; t++)
            {
                if (alpha[t] == 31)    Class[t][b] = 1; // AlphaClass_Full
                else if (alpha[t] > 0) Class[t][b] = 2; // AlphaClass_Partial
                else                   Class[t][b] = 0;
            }
        }
    }
};
static const TexelAlphaTables kTexelAlpha;

// Classes of a need-opaque polygon's texture, once a frame per texture; out-of-range reads get both classes.
u8 GLRenderer::TextureAlphaClass(const u8* vram, u32 texparam)
{
    u32 key = texparam & 0x1FF0FFFF; // address, size, format: wrap, flip and color 0 don't change it
    u32 slot = (key * 2654435761u) >> 20; // TexAlphaSlots = 4096, more than polygons, so never full
    while (TexAlphaStamp[slot] == TexAlphaFrame)
    {
        if (TexAlphaKey[slot] == key)
            return TexAlphaValue[slot];
        slot = (slot + 1) & (TexAlphaSlots - 1);
    }

    u32 format = (texparam >> 26) & 0x7;
    u32 addr = (texparam & 0xFFFF) << 3;
    u32 texels = (8u << ((texparam >> 20) & 0x7)) * (8u << ((texparam >> 23) & 0x7));

    u8 value = AlphaClass_Full | AlphaClass_Partial;
    u32 scanned = 0; // bytes read, for GLTRANS
    if ((format == 1 || format == 6) && addr + texels <= sizeof(GPU::VRAMFlat_Texture))
    {
        const u8* table = kTexelAlpha.Class[format == 6];
        const u8* p = vram + addr;
        value = 0;
        // in blocks, so it can stop once both are found
        for (u32 i = 0; i < texels && value != (AlphaClass_Full | AlphaClass_Partial); i += 256)
        {
            u32 end = std::min(i + 256, texels);
            u8 acc = 0;
            for (u32 j = i; j < end; j++)
                acc |= table[p[j]];
            value |= acc;
            scanned = end;
        }
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (TransStats)
    {
        TransStats->Sec.Textures += scanned > 0;
        TransStats->Sec.Texels += scanned;
    }
#else
    (void)scanned;
#endif

    TexAlphaStamp[slot] = TexAlphaFrame;
    TexAlphaKey[slot] = key;
    TexAlphaValue[slot] = value;
    return value;
}

// GLTransSkip bit 1: TransAlphaClass per polygon, deciding which draw passes by FinalColor and the texture's classes.
void GLRenderer::ClassifyTransAlpha(const GPU& gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    s64 start = TransStats ? GLStatsNowNs() : 0;
#endif
    if (++TexAlphaFrame == 0)
    {
        // the stamps wrapped: forget them all
        memset(TexAlphaStamp, 0, sizeof(TexAlphaStamp));
        TexAlphaFrame = 1;
    }

    bool texturing = (gpu.GPU3D.RenderDispCnt & (1<<0)) != 0;
    const u8* vram = gpu.VRAMFlat_Texture;

    for (int i = 0; i < NumFinalPolys; i++)
    {
        const Polygon* polygon = PolygonList[i].PolyData;
        u32 attr = polygon->Attr;
        if (polygon->IsShadowMask || !polygon->Translucent || (attr & 0x001F0000) != 0x001F0000)
        {
            TransAlphaClass[i] = AlphaClass_Full | AlphaClass_Partial;
            continue;
        }

        u32 format = (polygon->TexParam >> 26) & 0x7;
        u32 blendmode = (attr >> 4) & 0x3;
        u8 value;
        if (!texturing || format == 0 || (blendmode & 1))
            value = AlphaClass_Full;
        else
            value = TextureAlphaClass(vram, polygon->TexParam);
        TransAlphaClass[i] = value;

#ifdef MELONADE_DEBUG_TOOLS
        if (TransStats)
        {
            GLTransStats::Counters& sec = TransStats->Sec;
            sec.NeedOpaque++;
            if (value == AlphaClass_Full)          sec.Full++;
            else if (value == AlphaClass_Partial)  sec.Partial++;
            else if (value != 0)                   sec.Mixed++;
            else                                   sec.Neither++;
        }
#endif
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (TransStats)
    {
        s64 ns = GLStatsNowNs() - start;
        TransStats->Sec.ScanNs += ns;
        TransStats->Sec.PeakScanNs = std::max(TransStats->Sec.PeakScanNs, ns);
    }
#endif
}

// GLNoDiscard bit 1: whether the opaque shader can return a texel under alpha 31; scans every texel.
u8 GLRenderer::ScanOpaqueTexture(const u8* vram, u32 texparam, OpaqueTexEntry& entry)
{
    u32 format = (texparam >> 26) & 0x7;
    u32 addr = (texparam & 0xFFFF) << 3;
    u32 texels = (8u << ((texparam >> 20) & 0x7)) * (8u << ((texparam >> 23) & 0x7));
    const u32 vramSize = sizeof(GPU::VRAMFlat_Texture);

    entry.First0 = entry.First1 = 1;
    entry.Last0 = entry.Last1 = 0;

    u32 bytes = 0;
    switch (format)
    {
    case 2: bytes = texels / 4; break; // I2
    case 3: bytes = texels / 2; break; // I4
    case 4: bytes = texels; break;     // I8
    case 5: bytes = texels / 4; break; // 4x4 compressed: 4 bytes a block, plus the slot 1 index data
    case 7: bytes = texels * 2; break; // direct
    default: return TexScan_OutOfRange;
    }

    // Textures past TexMem's 512 KB read out of range, and a 4x4 texture across two slots takes palette words from two places.
    if (addr + bytes > vramSize)
        return TexScan_OutOfRange;
    if (format == 5 && (addr >> 17) != ((addr + bytes - 1) >> 17))
        return TexScan_OutOfRange;

    entry.First0 = addr / VRAMDirtyGranularity;
    entry.Last0 = (addr + bytes - 1) / VRAMDirtyGranularity;

#ifdef MELONADE_DEBUG_TOOLS
    if (OpaqueStats)
    {
        OpaqueStats->Sec.Textures++;
        OpaqueStats->Sec.Bytes += bytes;
    }
#endif

    const u8* p = vram + addr;
    bool found = false;
    if (format == 2)
    {
        // TextureFetch_I2: index 0 is alpha0, which TexParam bit 29 makes 0
        for (u32 i = 0; i < bytes && !found; i++)
        {
            u8 b = p[i];
            found = !(b & 0x03) || !(b & 0x0C) || !(b & 0x30) || !(b & 0xC0);
        }
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 3)
    {
        for (u32 i = 0; i < bytes && !found; i++)
            found = !(p[i] & 0x0F) || !(p[i] & 0xF0);
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 4)
    {
        for (u32 i = 0; i < bytes && !found; i++)
            found = p[i] == 0;
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 7)
    {
        // TextureFetch_Direct: alpha is bit 15, the high byte's bit 7 (addr is even)
        for (u32 i = 1; i < bytes && !found; i += 2)
            found = !(p[i] & 0x80);
        return found ? TexScan_Direct0 : TexScan_Opaque;
    }

    auto slot1Of = [](u32 a)
    {
        u32 s = 0x20000 + ((a & 0x1FFFC) >> 1);
        if (a >= 0x40000) s += 0x10000;
        return s;
    };
    entry.First1 = slot1Of(addr) / VRAMDirtyGranularity;
    entry.Last1 = (slot1Of(addr + bytes - 4) + 1) / VRAMDirtyGranularity;

    for (u32 i = 0; i < bytes && !found; i += 4)
    {
        u32 slot1 = slot1Of(addr + i);
        u32 palinfo = vram[slot1] | (vram[slot1 + 1] << 8);
        if ((palinfo >> 14) >= 2) continue;
        for (u32 j = 0; j < 4 && !found; j++)
        {
            u8 b = p[i + j];
            found = (b & 0x03) == 0x03 || (b & 0x0C) == 0x0C || (b & 0x30) == 0x30 || (b & 0xC0) == 0xC0;
        }
    }
    return found ? TexScan_Comp0 : TexScan_Opaque;
}

// GLNoDiscard bit 1: the cached ScanOpaqueTexture class, used while nothing it read has changed.
u8 GLRenderer::OpaqueTexClass(const u8* vram, u32 texparam)
{
    u32 key = texparam & 0x1FF0FFFF;
    u32 hash = (key * 2654435761u) >> 20; // OpaqueTexSlots = 4096
    u32 slot = hash;
    for (; OpaqueTexIndex[slot] >= 0; slot = (slot + 1) & (OpaqueTexSlots - 1))
    {
        const OpaqueTexEntry& e = OpaqueTex[OpaqueTexIndex[slot]];
        if (e.Key == key)
            return e.Value;
    }

    if (NumOpaqueTex == OpaqueTexMax)
    {
        // full: start over (textures that are still drawn get scanned again)
        ClearOpaqueTex();
        slot = hash;
    }

    OpaqueTexEntry& e = OpaqueTex[NumOpaqueTex];
    e.Key = key;
    e.Value = ScanOpaqueTexture(vram, texparam, e);
    OpaqueTexIndex[slot] = (s16)NumOpaqueTex;
    NumOpaqueTex++;
    return e.Value;
}

void GLRenderer::ClearOpaqueTex()
{
    memset(OpaqueTexIndex, 0xFF, sizeof(OpaqueTexIndex));
    NumOpaqueTex = 0;
}

// GLNoDiscard bit 1: drop cached scans that read a chunk changed by this frame's texture upload.
static_assert(VRAMDirtyGranularity == 512, "TexDirtyPrefix counts 512 byte chunks");
void GLRenderer::InvalidateOpaqueTex(const TexDirtyPrefix& dirty)
{
    if (dirty.Count() == 0)
        return;

    int kept = 0;
    for (int i = 0; i < NumOpaqueTex; i++)
    {
        const OpaqueTexEntry& e = OpaqueTex[i];
        if (dirty.Changed(e.First0, e.Last0) || dirty.Changed(e.First1, e.Last1))
            continue;
        OpaqueTex[kept++] = e;
    }
    if (kept == NumOpaqueTex)
        return;

    memset(OpaqueTexIndex, 0xFF, sizeof(OpaqueTexIndex));
    NumOpaqueTex = kept;
    for (int i = 0; i < kept; i++)
    {
        u32 slot = (OpaqueTex[i].Key * 2654435761u) >> 20;
        while (OpaqueTexIndex[slot] >= 0)
            slot = (slot + 1) & (OpaqueTexSlots - 1);
        OpaqueTexIndex[slot] = (s16)i;
    }
}

// GLNoDiscard bit 1: texture-decided opaque polygons get the no-discard key bit when the scan finds no texel under 31.
void GLRenderer::MarkScannedNoDiscard(const GPU& gpu, bool texturing)
{
#ifdef MELONADE_DEBUG_TOOLS
    s64 start = OpaqueStats ? GLStatsNowNs() : 0;
#endif
    const u8* vram = gpu.VRAMFlat_Texture;
    for (int i = 0; i < NumFinalPolys; i++)
    {
        RendererPolygon& rp = PolygonList[i];
        if (NoDiscardClass(rp.PolyData, texturing) != NoDiscard_Scan)
            continue;
        if (OpaqueTexClass(vram, rp.PolyData->TexParam) == TexScan_Opaque)
            rp.RenderKey |= RenderKey_NoDiscard;
    }
#ifdef MELONADE_DEBUG_TOOLS
    if (OpaqueStats)
        OpaqueStats->Sec.NdScanNs += GLStatsNowNs() - start;
#endif
}

namespace
{
// Heap decodes go into TexHeap on unit 2; restore the active unit so later binds do not land there.
struct TexHeapUploader : GLTexHeap::UploadSink
{
    bool Active = false;
    GLint PrevUnit = GL_TEXTURE0;
    GLenum Unit = 0;
    void Select(GLenum unit)
    {
        if (!Active)
        {
            glGetIntegerv(GL_ACTIVE_TEXTURE, &PrevUnit);
            Active = true;
        }
        if (Unit != unit)
        {
            glActiveTexture(unit);
            Unit = unit;
        }
    }
    void Upload(u32 x, u32 y, u32 w, u32 h, const u8* data) override
    {
        Select(GL_TEXTURE2);
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, data);
    }
    // GLTexCache 128: the color plane, bound on unit 4, uploaded like TexPalLinear.
    void UploadColor(u32 x, u32 y, u32 w, u32 h, const u16* data) override
    {
        Select(GL_TEXTURE4);
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, data);
    }
    void Restore()
    {
        if (Active)
            glActiveTexture((GLenum)PrevUnit);
        Active = false;
        Unit = 0;
    }
};
}

// GLTexCache: textured polygons the heap holds or can decode in the frame budget read it (TexWord = 0x40000000 | offset).
bool GLRenderer::AssignTexCache(const GPU& gpu, bool texturing)
{
    bool anyFull = false;
#ifdef MELONADE_DEBUG_TOOLS
    GLTexCacheStats* st = TexCacheStats.get();
    s64 start = st ? GLStatsNowNs() : 0;
    TexHeap->Timing = st != nullptr;
#endif
    TexHeap->BeginFrame();
    // GPU::GLTexCache 128: only with programs built for it and the plane there
    bool colorPlane = TexColorPlane && TexColorID != 0 && TexHeap->ColorPlane();

    if (texturing)
    {
        const u8* vram = gpu.VRAMFlat_Texture;
        TexHeapUploader uploader;
        // Polygons in a row often share a texture, so the last answer is reused for the same TexParam and palette.
        u32 lastParam = 0, lastPal = 0, lastOffset = 0;
        int lastResult = -1;
        GLTexHeap::Plane lastPlane = GLTexHeap::PlaneNone;
        for (int i = 0; i < NumFinalPolys; i++)
        {
            RendererPolygon& rp = PolygonList[i];
            const Polygon* polygon = rp.PolyData;
            u32 format = (polygon->TexParam >> 26) & 0x7;
            if (polygon->IsShadowMask || format == 0)
                continue;

            int result;
            u32 offset = 0;
            GLTexHeap::Plane plane = GLTexHeap::PlaneNone;
            if (lastResult >= 0 && polygon->TexParam == lastParam && polygon->TexPalette == lastPal)
            {
                offset = lastOffset;
                result = lastResult < GLTexHeap::NumServed ? GLTexHeap::Hit : lastResult;
                plane = lastPlane;
            }
            else
            {
                result = TexHeap->Use(vram, polygon->TexParam, polygon->TexPalette, uploader, offset, plane);
                lastParam = polygon->TexParam;
                lastPal = polygon->TexPalette;
                lastOffset = offset;
                lastResult = result;
                lastPlane = plane;
            }
            bool color = false, colorFull = false;
            if (result < GLTexHeap::NumServed)
            {
                rp.TexWord = 0x40000000 | offset;
                // Step 4a (128): the color plane's bits 22 (has one) and 23 (alpha from the record); 4b only while PlaneOk.
                if (colorPlane && plane == GLTexHeap::PlaneOk)
                {
                    color = true;
                    rp.TexWord |= TexWord_Color | ((format == 1 || format == 6) ? TexWord_RecAlpha : 0);
                }
                else if (TexColorOnly)
                {
                    // 256: cache-only programs have no record path, so a served texture without a color plane uses the twins.
                    colorFull = true;
                    rp.RenderKey |= RenderKey_TexFull;
                    anyFull = true;
                }
            }
            else if (TexCacheOnly)
            {
                // step 2: the old path is only in the twins. a key bit, so batches split here
                rp.RenderKey |= RenderKey_TexFull;
                anyFull = true;
            }

#ifdef MELONADE_DEBUG_TOOLS
            if (st)
            {
                // as CountOpaqueR1's: the shoelace area of the 1x vertices, in screens
                s64 sum = 0;
                u32 n = polygon->NumVertices;
                for (u32 j = 0; j < n; j++)
                {
                    const Vertex* va = polygon->Vertices[j];
                    const Vertex* vb = polygon->Vertices[(j + 1) < n ? (j + 1) : 0];
                    sum += (s64)va->FinalPosition[0] * vb->FinalPosition[1] - (s64)vb->FinalPosition[0] * va->FinalPosition[1];
                }
                double area = (sum < 0 ? -sum : sum) / (2.0 * 256 * 192);
                st->Sec.Polys[result]++;
                st->Sec.Area[result] += area;
                st->Sec.FormatArea[format] += area;
                if (result < GLTexHeap::NumServed)
                    st->Sec.FormatServed[format] += area;
                if (color)
                {
                    st->Sec.ColorPolys++;
                    st->Sec.ColorArea += area;
                }
                if (colorFull)
                {
                    st->Sec.ColorFullPolys++;
                    st->Sec.ColorFullArea += area;
                }
                // step 4b: served color-format polygons that read their records instead
                if (result < GLTexHeap::NumServed && plane == GLTexHeap::PlaneVolatile)
                {
                    st->Sec.ColorVolPolys++;
                    st->Sec.ColorVolArea += area;
                }
                if (result < GLTexHeap::NumServed && plane == GLTexHeap::PlaneBudget)
                {
                    st->Sec.ColorBudgetPolys++;
                    st->Sec.ColorBudgetArea += area;
                }
            }
#endif
        }
        uploader.Restore();
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (st)
    {
        s64 ns = GLStatsNowNs() - start;
        st->Sec.Frames++;
        st->Sec.Entries += TexHeap->NumEntries();
        st->Sec.UsedTexels += TexHeap->UsedTexels();
        if (TexHeap->ColorPlane())
            st->Sec.PalVolEntries += TexHeap->NumPalVolatile();
        st->Sec.AssignNs += ns;
        st->Sec.AssignPeakNs = std::max(st->Sec.AssignPeakNs, ns);

        // Step 2's batches: opaque and translucent polygons in list order, with and without RenderKey_TexFull.
        for (int translucent = 0; translucent < 2; translucent++)
        {
            bool cur = false;
            for (int i = 0; i < NumFinalPolys; )
            {
                const RendererPolygon* rp = &PolygonList[i];
                if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent != (translucent != 0)) { i++; continue; }
                bool full = PolyFull(rp);
                if (full != cur) { st->Sec.Switches++; cur = full; }
                st->Sec.Draws++;
                int end = i;
                while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType && PolygonList[end].RenderKey == rp->RenderKey)
                {
                    if (PolyFull(&PolygonList[end])) st->Sec.FullPolys++;
                    end++;
                }
                i = end;
            }
            if (cur) st->Sec.Switches++;

            for (int i = 0; i < NumFinalPolys; )
            {
                const RendererPolygon* rp = &PolygonList[i];
                if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent != (translucent != 0)) { i++; continue; }
                u32 key = rp->RenderKey & ~RenderKey_TexFull;
                st->Sec.DrawsBase++;
                int end = i + 1;
                while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                       && (PolygonList[end].RenderKey & ~RenderKey_TexFull) == key)
                    end++;
                i = end;
            }
        }
    }
#endif
    return anyFull;
}

#ifdef MELONADE_DEBUG_TOOLS
// SceneStats GLOPAQUE: the class of a modulate/toon/highlight texture at alpha 31, by the same scan as bit 1.
u8 GLRenderer::OpaqueTextureClass(const u8* vram, u32 texparam)
{
    u32 format = (texparam >> 26) & 0x7;
    bool color0 = (texparam & (1u << 29)) != 0;
    // alpha0 is 1.0: every texel comes out opaque without looking
    if (format >= 2 && format <= 4 && !color0)
        return GLOpaqueStats::TexPal;

    switch (OpaqueTexClass(vram, texparam))
    {
    case TexScan_Opaque: return GLOpaqueStats::TexOpaque;
    case TexScan_Index0: return GLOpaqueStats::Color0;
    case TexScan_Direct0: return GLOpaqueStats::Direct0;
    case TexScan_Comp0: return GLOpaqueStats::Comp0;
    default: return GLOpaqueStats::OutOfRange;
    }
}

// SceneStats GLOPAQUE: after ClassifyTransAlpha, by FinalColor and the opaque discard; counts only.
void GLRenderer::CountOpaqueR1(const GPU& gpu)
{
    GLOpaqueStats& st = *OpaqueStats;
    s64 start = GLStatsNowNs();

    bool wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;
    int b = wbuffer ? 1 : 0;
    st.Sec.Frames++;
    if (wbuffer) st.Sec.WFrames++;
    else         st.Sec.ZFrames++;

    bool texturing = (gpu.GPU3D.RenderDispCnt & (1<<0)) != 0;
    const u8* vram = gpu.VRAMFlat_Texture;

    for (int i = 0; i < NumFinalPolys; i++)
    {
        const Polygon* polygon = PolygonList[i].PolyData;
        if (polygon->IsShadowMask) continue;

        u32 attr = polygon->Attr;
        u32 alpha = (attr >> 16) & 0x1F;
        u32 format = (polygon->TexParam >> 26) & 0x7;
        u32 blendmode = (attr >> 4) & 0x3;

        int cls;
        if (polygon->Translucent)
        {
            if (alpha != 31) continue; // a plain translucent polygon, never in the opaque shader
            u8 v = TransAlphaClass[i];
            if (v == AlphaClass_Full)       cls = GLOpaqueStats::NeedFull;
            else if (v & AlphaClass_Full)   cls = GLOpaqueStats::NeedMixed;
            else                            cls = GLOpaqueStats::NeedNone;
        }
        else if (alpha == 0)
            cls = GLOpaqueStats::Alpha0;
        else if (!texturing || format == 0)
            cls = GLOpaqueStats::Untex;
        else if (blendmode & 1)
            cls = GLOpaqueStats::Decal;
        else
            cls = OpaqueTextureClass(vram, polygon->TexParam);

        s64 sum = 0;
        u32 n = polygon->NumVertices;
        for (u32 j = 0; j < n; j++)
        {
            const Vertex* va = polygon->Vertices[j];
            const Vertex* vb = polygon->Vertices[(j + 1) < n ? (j + 1) : 0];
            sum += (s64)va->FinalPosition[0] * vb->FinalPosition[1] - (s64)vb->FinalPosition[0] * va->FinalPosition[1];
        }
        double area = (sum < 0 ? -sum : sum) / (2.0 * 256 * 192);

        st.Sec.Polys[b][cls]++;
        st.Sec.Area[b][cls] += area;
        if (!wbuffer && (PolygonList[i].RenderKey & RenderKey_NoDiscard))
        {
            st.Sec.NoDiscard++;
            st.Sec.NoDiscardArea += area;
        }
    }

    // GLNoDiscard's batches: the opaque loop over the same list with and without the key bit.
    if (!wbuffer)
    {
        bool cur = false;
        for (int i = 0; i < NumFinalPolys; )
        {
            const RendererPolygon* rp = &PolygonList[i];
            if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent) { i++; continue; }

            bool nd = (rp->RenderKey & RenderKey_NoDiscard) != 0;
            if (nd != cur) { st.Sec.ProgSwitches++; cur = nd; }
            st.Sec.Draws++;
            int end = i + 1;
            // without GPU::GLTexCache step 2's bit, whose batches GLTEXCACHE counts
            while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                   && (PolygonList[end].RenderKey & ~RenderKey_TexFull) == (rp->RenderKey & ~RenderKey_TexFull))
                end++;
            i = end;
        }
        if (cur) st.Sec.ProgSwitches++;

        for (int i = 0; i < NumFinalPolys; )
        {
            const RendererPolygon* rp = &PolygonList[i];
            if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent) { i++; continue; }

            u32 key = rp->RenderKey & ~(RenderKey_NoDiscard | RenderKey_TexFull);
            st.Sec.DrawsBase++;
            int end = i + 1;
            while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                   && (PolygonList[end].RenderKey & ~(RenderKey_NoDiscard | RenderKey_TexFull)) == key)
                end++;
            i = end;
        }
    }

    st.Sec.ScanNs += GLStatsNowNs() - start;
}
#endif

void GLRenderer::LogFrameStats(const GPU3D& gpu3d)
{
    // debug: what kinds of polygons the frame has, to find what a game draws its shadows with
    int numopaque = 0, numtrans = 0, nummasks = 0, numshadows = 0;
    int numequalopaque = 0, numequaltrans = 0, numequaltransdepth = 0;
    for (int i = 0; i < NumFinalPolys; i++)
    {
        const Polygon* polygon = PolygonList[i].PolyData;
        if (polygon->Translucent) numtrans++;
        else                      numopaque++;
        if (polygon->IsShadowMask) nummasks++;
        else if (polygon->IsShadow) numshadows++;

        if (!(polygon->Attr & (1<<14))) continue;
        if (!polygon->Translucent) numequalopaque++;
        else
        {
            numequaltrans++;
            if (polygon->Attr & (1<<11)) numequaltransdepth++;
        }
    }

    bool wbuffer = gpu3d.RenderNumPolygons && gpu3d.RenderPolygonRAM[0]->WBuffer;
    Platform::Log(Platform::LogLevel::Info,
                  "SHADOWSTATS f=%u %c polys=%d opaque=%d trans=%d masks=%d shadows=%d eq_opaque=%d eq_trans=%d eq_trans_dw=%d\n",
                  ShadowLogFrame, wbuffer ? 'W' : 'Z', NumFinalPolys, numopaque, numtrans, nummasks, numshadows,
                  numequalopaque, numequaltrans, numequaltransdepth);
}

int GLRenderer::BeginShadowLogQuery()
{
    // GLES only has 'any samples passed', which is enough to see a shadow that drew nothing
    if (!ShadowLogActive || NumShadowLogQueries >= 64) return -1;

    if (!ShadowLogQueries[0]) glGenQueries(64, ShadowLogQueries);
    glBeginQuery(GL_ANY_SAMPLES_PASSED, ShadowLogQueries[NumShadowLogQueries]);
    return NumShadowLogQueries++;
}

void GLRenderer::LogShadowPolygon(char type, int i, int query)
{
    if (!ShadowLogActive || NumShadowLogEntries >= 64) return;

    const Polygon* polygon = PolygonList[i].PolyData;
    ShadowLogEntry& entry = ShadowLogEntries[NumShadowLogEntries++];
    entry.Type = type;
    entry.Index = i;
    entry.Attr = polygon->Attr;
    entry.WBuffer = polygon->WBuffer;
    entry.FacingView = polygon->FacingView;
    entry.YTop = polygon->YTop;
    entry.YBottom = polygon->YBottom;
    entry.ZMin = 0xFFFFFFFF;
    entry.ZMax = 0;
    for (u32 v = 0; v < polygon->NumVertices; v++)
    {
        entry.ZMin = std::min(entry.ZMin, (u32)polygon->FinalZ[v]);
        entry.ZMax = std::max(entry.ZMax, (u32)polygon->FinalZ[v]);
    }
    entry.Query = query;
}

void GLRenderer::FlushShadowLog()
{
    // One line per frame: masks (M) and shadows (S) in pass 3 order, with attr, buffer type, facing, depth range, pixels.
    char line[3072];
    int len = snprintf(line, sizeof(line), "SHADOWLOG f=%u", ShadowLogFrame);

    for (int i = 0; i < NumShadowLogEntries && len < (int)sizeof(line) - 96; i++)
    {
        const ShadowLogEntry& entry = ShadowLogEntries[i];
        len += snprintf(line + len, sizeof(line) - len, " | %c%d id=%u a=%08X %c%c y=%d-%d z=%X-%X",
                        entry.Type, entry.Index, (entry.Attr >> 24) & 0x3F, entry.Attr,
                        entry.WBuffer ? 'W' : 'Z', entry.FacingView ? 'F' : 'B',
                        entry.YTop, entry.YBottom, entry.ZMin, entry.ZMax);

        if (entry.Query >= 0)
        {
            GLuint passed = 0;
            glGetQueryObjectuiv(ShadowLogQueries[entry.Query], GL_QUERY_RESULT, &passed);
            len += snprintf(line + len, sizeof(line) - len, " px=%u", passed);
        }
    }

    Platform::Log(Platform::LogLevel::Info, "%s\n", line);

    NumShadowLogEntries = 0;
    NumShadowLogQueries = 0;
}

void GLRenderer::RenderSceneChunk(const GPU3D& gpu3d, int y, int h)
{
    bool wbuffer = gpu3d.RenderPolygonRAM[0]->WBuffer;

    if (h != 192) glScissor(0, y*ScaleFactor, ScreenW, h*ScaleFactor);

    GLboolean fogenable = (gpu3d.RenderDispCnt & (1<<7)) ? GL_TRUE : GL_FALSE;
    // Attr A, the other-camera tag, is written by every depth-writing draw while the frontend wants depth.
    const GLboolean tagmask = DepthWanted ? GL_TRUE : GL_FALSE;
    auto transtagmask = [tagmask](u32 polyattr) { return (polyattr & (1<<11)) ? tagmask : GL_FALSE; };

    // TODO: proper 'equal' depth test!
    // (has margin of +-0x200 in Z-buffer mode, +-0xFF in W-buffer mode)
    // for now we're using GL_LEQUAL to make it work to some extent

    // pass 1: opaque pixels

    GL_TIMER(Opaque);
    FRAG_PASS(Opaque);
    UseRenderShader(wbuffer, RenderMode_Opaque);
    glLineWidth(1.0);

    glColorMaski(1, GL_TRUE, GL_TRUE, fogenable, tagmask);

    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);

    glBindVertexArray(VertexArrayID);

    for (int i = 0; i < NumFinalPolys; )
    {
        RendererPolygon* rp = &PolygonList[i];

        if (rp->PolyData->IsShadowMask) { i++; continue; }
        if (rp->PolyData->Translucent) { i++; continue; }

        // GLNoDiscard: the batch's program; RenderKey_NoDiscard is part of the batch key.
        UseRenderShader(wbuffer, RenderMode_Opaque, false, (rp->RenderKey & RenderKey_NoDiscard) != 0, PolyFull(rp));

        if (rp->PolyData->Attr & (1<<14))
            glDepthFunc(GL_LEQUAL);
        else
            glDepthFunc(GL_LESS);

        u32 polyattr = rp->PolyData->Attr;
        u32 polyid = (polyattr >> 24) & 0x3F;

        glStencilFunc(GL_ALWAYS, polyid, 0xFF);
        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
        glStencilMask(0xFF);

        SetPolygonDepthBias(polyattr);
        i += RenderPolygonBatch(i);
    }

    // GLSeams bit 1: draw skirts after all opaque polygons, only over the clear plane by stencil (0xFF, or 0xBF with FetchClear0).
    if (PosGrow)
    {
        for (int i = 0; i < NumFinalPolys; )
        {
            RendererPolygon* rp = &PolygonList[i];

            if (rp->PolyData->IsShadowMask) { i++; continue; }
            if (rp->PolyData->Translucent) { i++; continue; }

            UseRenderShader(wbuffer, RenderMode_Opaque, false, (rp->RenderKey & RenderKey_NoDiscard) != 0, PolyFull(rp));

            if (rp->PolyData->Attr & (1<<14))
                glDepthFunc(GL_LEQUAL);
            else
                glDepthFunc(GL_LESS);

            u32 polyattr = rp->PolyData->Attr;
            u32 polyid = (polyattr >> 24) & 0x3F;

            glStencilFunc(GL_LESS, polyid, 0x80);
            glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
            glStencilMask(0xFF);

            SetPolygonDepthBias(polyattr);
            i += RenderSkirtBatch(i);
        }
    }

    // GLEdgeMark 1: opaque draws set attr G; translucent ones mask it off, keeping the opaque pixel's flag and ID like software.

    glEnable(GL_BLEND);
    glBlendEquationSeparate(GL_FUNC_ADD, GL_MAX);

    if (gpu3d.RenderDispCnt & (1<<3))
        glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE);
    else
        glBlendFuncSeparate(GL_ONE, GL_ZERO, GL_ONE, GL_ONE);
    // The attr target takes its source as is, so the tag keeps the fog bit where the tag is 0.
    glBlendEquationSeparatei(1, GL_FUNC_ADD, GL_FUNC_ADD);
    glBlendFuncSeparatei(1, GL_ONE, GL_ZERO, GL_ONE, GL_ZERO);

    glLineWidth(1.0);

    // GLTransSkip bit 1: skip a need-opaque draw that would discard every fragment; shadows keep their stencil draws.
    bool alphaClasses = (GLTransSkip & 2) != 0;
    // redrawn: bit 0 already leaves the opaque draw out
    auto needsDraws = [&](int i, bool needopaque, bool redrawn, bool& drawopaque, bool& drawtrans)
    {
        drawopaque = needopaque && !redrawn;
        drawtrans = true;
        if (!needopaque || !alphaClasses) return;

        u8 value = TransAlphaClass[i];
        if (drawopaque && !(value & AlphaClass_Full))
        {
            drawopaque = false;
            TRANS_SKIPPED(Skip1Opaque);
        }
        if (!(value & AlphaClass_Partial) && !PolygonList[i].PolyData->IsShadow)
        {
            drawtrans = false;
            TRANS_SKIPPED(Skip1Trans);
        }
    };

    if (NumOpaqueFinalPolys > -1)
    {
        bool clear0 = (gpu3d.RenderClearAttr1 & 0x001F0000) == 0;

        bool pass2 = clear0 && !FetchClear0;
#ifdef MELONADE_DEBUG_TOOLS
        if (TransStats && clear0)
        {
            TransStats->Sec.Clear0Frames++;
            TransStats->Sec.FetchFrames += FetchClear0;
        }
#endif

        // pass 2: if needed, render translucent pixels that are against background pixels
        // when background alpha is zero, those need to be rendered with blending disabled
        // With a clear bitmap this still tests the clear attribute's alpha, not the bitmap's; upstream's GL renderer has the same gap.

        if (pass2)
        {
            GL_TIMER(Clear0);
            FRAG_PASS(Clear0);
            glDisable(GL_BLEND);

            for (int i = 0; i < NumFinalPolys; )
            {
                RendererPolygon* rp = &PolygonList[i];

                if (rp->PolyData->IsShadowMask)
                {
                    // draw actual shadow mask

                    UseRenderShader(wbuffer, RenderMode_ShadowMask);

                    glDisable(GL_BLEND);
                    glColorMaski(0, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glDepthMask(GL_FALSE);

                    glDepthFunc(GL_LESS);
                    glStencilFunc(GL_EQUAL, 0xFF, 0xFF);
                    glStencilOp(GL_KEEP, GL_INVERT, GL_KEEP);
                    glStencilMask(0x01);

                    SetDepthBias(0.0f);
                    i += RenderPolygonBatch(i);
                }
                else if (rp->PolyData->Translucent)
                {
                    bool needopaque = ((rp->PolyData->Attr & 0x001F0000) == 0x001F0000);

                    u32 polyattr = rp->PolyData->Attr;
                    u32 polyid = (polyattr >> 24) & 0x3F;

                    if (polyattr & (1<<14))
                        glDepthFunc(GL_LEQUAL);
                    else
                        glDepthFunc(GL_LESS);

                    bool drawopaque, drawtrans;
                    needsDraws(i, needopaque, false, drawopaque, drawtrans);

                    if (drawopaque)
                    {
                        UseRenderShader(wbuffer, RenderMode_Opaque, false, false, PolyFull(rp));

                        glDisable(GL_BLEND);
                        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                        glColorMaski(1, GL_TRUE, GL_TRUE, fogenable, tagmask);

                        glStencilFunc(GL_ALWAYS, polyid, 0xFF);
                        glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
                        glStencilMask(0xFF);

                        glDepthMask(GL_TRUE);

                        SetPolygonDepthBias(polyattr);
                        RenderSinglePolygon(i);
                    }
                    else if (needopaque)
                    {
                        // Translucent draws of this pass keep the blend state they find, which a shadow before them can turn on.
                        glDisable(GL_BLEND);
                    }

                    // only a need-opaque polygon, which is drawn on its own
                    if (!drawtrans) { i++; continue; }

                    UseRenderShader(wbuffer, RenderMode_Translucent, false, false, PolyFull(rp));

                    GLboolean transfog;
                    if (!(polyattr & (1<<15))) transfog = fogenable;
                    else                       transfog = GL_FALSE;

                    if (rp->PolyData->IsShadow)
                    {
                        // shadow against clear-plane will only pass if its polyID matches that of the clear plane
                        u32 clrpolyid = (gpu3d.RenderClearAttr1 >> 24) & 0x3F;
                        if (polyid != clrpolyid) { i++; continue; }

                        glEnable(GL_BLEND);
                        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                        glColorMaski(1, GL_FALSE, GL_FALSE, transfog, transtagmask(polyattr));

                        glStencilFunc(GL_EQUAL, 0xFE, 0xFF);
                        glStencilOp(GL_KEEP, GL_KEEP, GL_INVERT);
                        glStencilMask(~(0x40|polyid)); // heheh

                        if (polyattr & (1<<11)) glDepthMask(GL_TRUE);
                        else                    glDepthMask(GL_FALSE);

                        SetPolygonDepthBias(polyattr);
                        i += needopaque ? RenderSinglePolygon(i) : RenderPolygonBatch(i);
                    }
                    else
                    {
                        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                        glColorMaski(1, GL_FALSE, GL_FALSE, transfog, transtagmask(polyattr));

                        glStencilFunc(GL_EQUAL, 0xFF, 0xFE);
                        glStencilOp(GL_KEEP, GL_KEEP, GL_INVERT);
                        glStencilMask(~(0x40|polyid)); // heheh

                        if (polyattr & (1<<11)) glDepthMask(GL_TRUE);
                        else                    glDepthMask(GL_FALSE);

                        SetPolygonDepthBias(polyattr);
                        i += needopaque ? RenderSinglePolygon(i) : RenderPolygonBatch(i);
                    }
                }
                else
                    i++;
            }

            glEnable(GL_BLEND);
            glStencilMask(0xFF);
        }

        // pass 3: translucent pixels

        GL_TIMER(Trans);
        FRAG_PASS(Trans);

        // ShadowMaskLineClear: clear shadow bits per line like software, unless the last polygon on the line was a mask.
        bool lastWasMask[192] {};
        int nextLinePoly = 0;
        bool maskCleared = false;

        // with fewer than two masks, the first one's full clear is all there is
        bool trackLines = false;
        if (ShadowMaskLineClear)
        {
            int nummasks = 0;
            for (int i = 0; i < NumFinalPolys && nummasks < 2; i++)
                if (PolygonList[i].PolyData->IsShadowMask) nummasks++;
            trackLines = (nummasks >= 2);
        }

        for (int i = 0; i < NumFinalPolys; )
        {
            RendererPolygon* rp = &PolygonList[i];

            if (trackLines)
            {
                for (; nextLinePoly < i; nextLinePoly++)
                {
                    const Polygon* polygon = PolygonList[nextLinePoly].PolyData;
                    int ytop, ybottom;
                    GetPolygonLines(polygon, ytop, ybottom);
                    for (int y = ytop; y < ybottom; y++)
                        lastWasMask[y] = polygon->IsShadowMask;
                }
            }

            if (rp->PolyData->IsShadowMask)
            {
                // clear shadow bits in stencil buffer
                // The first mask clears the whole screen, which also drops the bits left by the clear plane and pass 2.

                glStencilMask(0x80);
                if (!ShadowMaskLineClear || !maskCleared)
                {
                    glClear(GL_STENCIL_BUFFER_BIT);
                    maskCleared = true;
                }
                else
                    ClearShadowMaskLines(rp->PolyData, lastWasMask);

                // draw actual shadow mask

                UseRenderShader(wbuffer, RenderMode_ShadowMask);

                glDisable(GL_BLEND);
                glColorMaski(0, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                glDepthMask(GL_FALSE);

                glStencilFunc(GL_ALWAYS, 0x80, 0x80);
                LogShadowPolygon('M', i, -1);

                // one at a time, so each mask's clear comes right before it
                if (ShadowMaskDepthTest && (rp->PolyData->Attr & (1<<14)))
                {
                    // Depth-equal mask: the DS test passes within a margin, so mark more than that in front, then more than that behind.
                    float margin = wbuffer ? 255.0f : 512.0f;

                    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);

                    glDepthFunc(GL_LESS);
                    SetDepthBias(margin);
                    if (ShadowMaskLineClear) RenderSinglePolygon(i);
                    else                     RenderPolygonBatch(i);

                    glDepthFunc(GL_GREATER);
                    SetDepthBias(-margin);
                    i += ShadowMaskLineClear ? RenderSinglePolygon(i) : RenderPolygonBatch(i);
                }
                else
                {
                    glDepthFunc(GL_LESS);
                    glStencilOp(GL_KEEP, GL_REPLACE, GL_KEEP);

                    SetDepthBias(0.0f);
                    i += ShadowMaskLineClear ? RenderSinglePolygon(i) : RenderPolygonBatch(i);
                }
            }
            else if (rp->PolyData->Translucent)
            {
                bool needopaque = ((rp->PolyData->Attr & 0x001F0000) == 0x001F0000);

                u32 polyattr = rp->PolyData->Attr;
                u32 polyid = (polyattr >> 24) & 0x3F;

                if (polyattr & (1<<14))
                    glDepthFunc(GL_LEQUAL);
                else
                    glDepthFunc(GL_LESS);

                // GLTransSkip bit 0: pass 2 drew this opaque part, so GL_LESS fails and nothing is written; depth-equal still draws.
                bool redrawn = needopaque && pass2 && (GLTransSkip & 1) && !(polyattr & (1<<14));
                if (redrawn)
                    TRANS_SKIPPED(Skip0);

                bool drawopaque, drawtrans;
                needsDraws(i, needopaque, redrawn, drawopaque, drawtrans);

                if (drawopaque)
                {
                    UseRenderShader(wbuffer, RenderMode_Opaque, false, false, PolyFull(rp));

                    glDisable(GL_BLEND);
                    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glColorMaski(1, GL_TRUE, GL_TRUE, fogenable, tagmask);

                    glStencilFunc(GL_ALWAYS, polyid, 0xFF);
                    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
                    glStencilMask(0xFF);

                    glDepthMask(GL_TRUE);

                    SetPolygonDepthBias(polyattr);
                    RenderSinglePolygon(i);
                }

                // only a need-opaque polygon that isn't a shadow, which is drawn on its own
                if (!drawtrans) { i++; continue; }

                // bit 2: the framebuffer fetch program, for all but shadows
                bool fetch = FetchClear0 && !rp->PolyData->IsShadow;
                UseRenderShader(wbuffer, RenderMode_Translucent, fetch, false, PolyFull(rp));

                GLboolean transfog;
                if (!(polyattr & (1<<15))) transfog = fogenable;
                else                       transfog = GL_FALSE;

                if (rp->PolyData->IsShadow)
                {
                    // Depth-equal shadow: test the polygon moved forward by the margin, only with maskdepth.
                    bool depthbias = (polyattr & (1<<14)) &&
                        (EqualDepthMargin || (ShadowMaskDepthTest && !(polyattr & (1<<11))));
                    float bias = 0.0f;
                    if (depthbias) bias = wbuffer ? -255.0f : -512.0f;
                    SetDepthBias(bias);

                    glDisable(GL_BLEND);
                    glColorMaski(0, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
                    glDepthMask(GL_FALSE);
                    glStencilFunc(GL_EQUAL, polyid, 0x3F);
                    glStencilOp(GL_KEEP, GL_KEEP, GL_ZERO);
                    glStencilMask(0x80);

                    RenderSinglePolygon(i);

                    glEnable(GL_BLEND);
                    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glColorMaski(1, GL_FALSE, GL_FALSE, transfog, transtagmask(polyattr));

                    glStencilFunc(GL_EQUAL, 0xC0|polyid, 0x80);
                    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
                    glStencilMask(0x7F);

                    if (polyattr & (1<<11)) glDepthMask(GL_TRUE);
                    else                    glDepthMask(GL_FALSE);

                    int query = BeginShadowLogQuery();
                    LogShadowPolygon('S', i, query);

                    i += RenderSinglePolygon(i);

                    if (query >= 0) glEndQuery(GL_ANY_SAMPLES_PASSED);
                }
                else
                {
                    // the fetch program blends itself
                    if (fetch) glDisable(GL_BLEND);
                    else       glEnable(GL_BLEND);
                    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
                    glColorMaski(1, GL_FALSE, GL_FALSE, transfog, transtagmask(polyattr));

                    glStencilFunc(GL_NOTEQUAL, 0x40|polyid, 0x7F);
                    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
                    glStencilMask(0x7F);

                    if (polyattr & (1<<11)) glDepthMask(GL_TRUE);
                    else                    glDepthMask(GL_FALSE);

                    SetPolygonDepthBias(polyattr);
                    i += needopaque ? RenderSinglePolygon(i) : RenderPolygonBatch(i);
                }
            }
            else
            {
                // opaque shadows were drawn in pass 1, without the mask
                if (rp->PolyData->IsShadow) LogShadowPolygon('O', i, -1);
                i++;
            }
        }
    }

#ifdef MELONADE_DEBUG_TOOLS
    // SCENEFRAGS' covered count with a clear alpha of 0 goes by color alpha before fog changes it.
    if (FragCounter && (gpu3d.RenderClearAttr1 & 0x001F0000) == 0)
        CountCoveredByAlpha();
#endif

    // GLEdgeSkip: the edge draw cannot change a pixel when nothing set the edge flag this frame.
    bool edgepass = (gpu3d.RenderDispCnt & (1<<5)) && (EdgeMark != 0 || !EdgeSkip);
    bool fogpass = (gpu3d.RenderDispCnt & (1<<7)) != 0;

    if (edgepass || fogpass) // fog/edge enabled
    {
        // the depth buffer's detach goes with the first of them
        if (edgepass) GL_TIMER(Edge);
        else          GL_TIMER(Fog);

        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);

        glEnable(GL_BLEND);
        glBlendEquationSeparate(GL_FUNC_ADD, GL_FUNC_ADD);

        glDepthFunc(GL_ALWAYS);
        glDepthMask(GL_FALSE);
        glStencilFunc(GL_ALWAYS, 0, 0);
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
        glStencilMask(0);
        // While depth and stencil writing operations are disabled by the commands above, the fact that the same texture is used as both input and output results in undefined
        // behaviour, which manifests as visual artifacts on some devices. Depth/stencil texture is attached again after fog/edge rendering
        glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, 0, 0);

        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, DepthBufferTex);
        glActiveTexture(GL_TEXTURE1);
        glBindTexture(GL_TEXTURE_2D, AttrBufferTex);

        glBindBuffer(GL_ARRAY_BUFFER, ClearVertexBufferID);
        glBindVertexArray(ClearVertexArrayID);

        if (edgepass)
        {
            // Edge marking: a flagged pixel whose neighbor one DS pixel away has another opaque ID and is further.
            glUseProgram(FinalPassEdgeShader);
            glUniform1i(EdgeULoc[0], ScaleFactor);
            glUniform1f(EdgeULoc[1], (wbuffer ? 255.0f : 512.0f) / 16777216.0f);
            glUniform1i(EdgeULoc[2], (gpu3d.RenderClearAttr1 >> 24) & 0x3F);
            glUniform1f(EdgeULoc[3], (float)(((gpu3d.RenderClearAttr2 & 0x7FFF) * 0x200) + 0x1FF) / 16777216.0f);
            glUniform1i(EdgeULoc[4], EdgeFast & 1);

            glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE);

            // GLEdgeFast bit 0: only flagged pixels inside OpaqueBox can change; no stencil test as the depth/stencil texture is detached.
            bool scissor = (EdgeFast & 1) && EdgeMark != 0;
            if (scissor)
            {
                // an empty box (nothing drawn opaque, which turns EdgeMark off anyway) scissors everything away
                s32 x0 = 0, y0 = 0, w = 0, h = 0;
                if (OpaqueBox[0] <= OpaqueBox[2] && OpaqueBox[1] <= OpaqueBox[3])
                {
                    x0 = std::clamp(OpaqueBox[0], 0, ScreenW);
                    y0 = std::clamp(OpaqueBox[1], 0, ScreenH);
                    w = std::clamp(OpaqueBox[2], 0, ScreenW) - x0;
                    h = std::clamp(OpaqueBox[3], 0, ScreenH) - y0;
                }
                glEnable(GL_SCISSOR_TEST);
                glScissor(x0, y0, w, h);
            }

            glDrawArrays(GL_TRIANGLES, 0, 2*3);

            if (scissor)
                glDisable(GL_SCISSOR_TEST);
        }

        if (fogpass)
        {
            // fog

            if (edgepass) GL_TIMER(Fog);
            glUseProgram(FinalPassFogShader);

            if (gpu3d.RenderDispCnt & (1<<6))
                glBlendFuncSeparate(GL_ZERO, GL_ONE, GL_CONSTANT_COLOR, GL_ONE_MINUS_SRC_ALPHA);
            else
                glBlendFuncSeparate(GL_CONSTANT_COLOR, GL_ONE_MINUS_SRC_ALPHA, GL_CONSTANT_COLOR, GL_ONE_MINUS_SRC_ALPHA);

            {
                u32 c = gpu3d.RenderFogColor;
                u32 r = c & 0x1F;
                u32 g = (c >> 5) & 0x1F;
                u32 b = (c >> 10) & 0x1F;
                u32 a = (c >> 16) & 0x1F;

                glBlendColor((float)b/31.0, (float)g/31.0, (float)r/31.0, (float)a/31.0);
            }

            glDrawArrays(GL_TRIANGLES, 0, 2*3);
        }

        glFramebufferTexture(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, DepthBufferTex, 0);
    }
}


template <u32 Size>
static bool AnyDirty(const NonStupidBitField<Size>& dirty, u32 start, u32 count)
{
    for (u32 i = start; i < start + count; i++)
        if (dirty[i]) return true;
    return false;
}

void GLRenderer::RenderFrame(GPU& gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    if (gpu.GLTimers || Timers || gpu.SceneStats == 2 || FragCounter)
        UpdateDebugStats(gpu);

    // GLTRANS goes with SCENESTATS
    if (gpu.SceneStats && !TransStats)
        TransStats = std::make_unique<GLTransStats>();
    else if (!gpu.SceneStats && TransStats)
        TransStats.reset();
    if (TransStats)
        TransStats->FrameStart(GLStatsNowNs(), gpu.GLTransSkip);
    // GLOPAQUE (the R1 count) goes with it
    if (gpu.SceneStats && !OpaqueStats)
        OpaqueStats = std::make_unique<GLOpaqueStats>();
    else if (!gpu.SceneStats && OpaqueStats)
        OpaqueStats.reset();
    if (OpaqueStats)
        OpaqueStats->FrameStart(GLStatsNowNs());
    // GLTEXCACHE too, while the heap exists (GPU::GLTexCache)
    if (gpu.SceneStats && TexHeap && !TexCacheStats)
    {
        TexCacheStats = std::make_unique<GLTexCacheStats>();
        TexHeap->Sec = {};
    }
    else if ((!gpu.SceneStats || !TexHeap) && TexCacheStats)
        TexCacheStats.reset();
    if (TexCacheStats)
        TexCacheStats->FrameStart(GLStatsNowNs(), *TexHeap, TexCacheAsked);
#endif
    // whether line 0 of this frame read the 3D back, for AdaptiveSkipGuards
    bool captured = CapturedSinceRender;
    if (gpu.VCount == 215)
        CapturedSinceRender = false;

    bool keep = KeepRequested;
    KeepRequested = false;
    // an earlier readback is of the frame this replaces (a skipped one too, to keep it simple)
    EarlyCapture = false;
    // the frontend no longer asks for depth (a kept one is gone, as the Blit after its render ran)
    if (!DepthWanted && (DepthOutTex || SpareDepthOutTex))
        FreeDepthOut();

    // Same path as software and compute: DeriveState gathers dirty 512-byte chunks once per frame and only their rows upload.
    auto textureDirty = gpu.VRAMDirty_Texture.DeriveState(gpu.VRAMMap_Texture, gpu);
    auto texPalDirty = gpu.VRAMDirty_TexPal.DeriveState(gpu.VRAMMap_TexPal, gpu);

    bool textureChanged = gpu.MakeVRAMFlat_TextureCoherent(textureDirty);
    bool texPalChanged = gpu.MakeVRAMFlat_TexPalCoherent(texPalDirty);

    if (TexMemDirtyAll)
    {
        textureDirty.SetRange(0, 512*1024 / VRAMDirtyGranularity);
        texPalDirty.SetRange(0, 96*1024 / VRAMDirtyGranularity);
        textureChanged = texPalChanged = true;
        TexMemDirtyAll = false;
    }

    // Run every frame so cached texture scans, the heap and texture hashes never go stale; palette RAM does not matter.
    const bool wantsHashes = NumHiddenTextures || NumLightTextures || NumUiTextures || NumFocusTextures || TexList;
    if (wantsHashes && !TexHashes)
        TexHashes = std::make_unique<GLTexHashes>();
    else if (!wantsHashes && TexHashes)
        TexHashes.reset();
    if (textureChanged && (NumOpaqueTex || TexHeap || TexHashes))
        TextureDirtyPrefix.Build(textureDirty);
    if (gpu.GLNoDiscard & 4)
        ClearOpaqueTex();
    else if (textureChanged && NumOpaqueTex)
        InvalidateOpaqueTex(TextureDirtyPrefix);
    if (textureChanged && TexHeap)
        TexHeap->Invalidate(TextureDirtyPrefix);
    // GLTexCache 128: color planes over a changed palette chunk are hashed again at their next use.
    const bool colorPlanes = TexHeap && TexHeap->ColorPlane();
    if (texPalChanged && (colorPlanes || TexHashes))
        TexPalettePrefix.Build(texPalDirty);
    if (texPalChanged && colorPlanes)
        TexHeap->InvalidatePalette(TexPalettePrefix);
    // the texture hashes read VRAMFlat_Texture and VRAMFlat_TexPal, which just changed in these chunks
    if (TexHashes && (textureChanged || texPalChanged))
        TexHashes->Invalidate(textureChanged ? &TextureDirtyPrefix : nullptr, texPalChanged ? &TexPalettePrefix : nullptr);

    // Targets match the polygons drawn here; this runs after the frame's Blit, and only when targets stay with a kept Blit.
    if (ResizeTargets(BetterPolygons, ScaleFactor, FrameTarget(gpu)))
        keep = false;

    // A GLSeams change forces a redraw even for a still scene, so the toggle shows.
    bool seamsChanged = gpu.GLSeams != SeamsDrawn;
    SeamsDrawn = gpu.GLSeams;

    // Nothing changed, so MainFramebuffer still holds the frame; draw again if the frontend wants depth GLClearFast dropped.
    bool needsDepth = DepthWanted && !DepthOutValid && !DepthResolveFailed;
    // and the sun shadows go into the depth's flags, so new ones need the frame drawn again
    bool sunChanged = DepthWanted && Sun != SunDrawn;
    // and new hidden textures change what's drawn, new light and UI textures the depth's flags, and new focus textures its focus
    bool mustDraw = TargetsChanged || seamsChanged || needsDepth || sunChanged || HiddenTexturesChanged || LightTexturesChanged
        || UiTexturesChanged || FocusTexturesChanged;
    bool changed = mustDraw || textureChanged || texPalChanged || !gpu.GPU3D.RenderFrameIdentical;
    // nor when the render before was left out by adaptive 3D, as MainFramebuffer is older than the scene
    if (!changed && !AdaptiveStale)
    {
#ifdef MELONADE_DEBUG_TOOLS
        if (Timers)
            Timers->Sec.Skipped++;
#endif
        if (gpu.VCount == 215)
            Cadence.NoteIdentical();
        return;
    }

    // Adaptive3D: a left-out frame returns like an identical one, keeping MainFramebuffer; a divisor of 1 always draws.
    if (gpu.VCount == 215 && !AdaptiveRedraw)
    {
        int divisor = std::clamp(gpu.Adaptive3D, 1, AdaptiveCadence::MaxDivisor);
        // mustDraw's terms, told apart for the refusal counts
        u32 drawWhy = (TargetsChanged ? 1u << AdaptiveWhy_Targets : 0) | (seamsChanged ? 1u << AdaptiveWhy_Seams : 0)
            | (needsDepth ? 1u << AdaptiveWhy_NeedsDepth : 0) | (sunChanged ? 1u << AdaptiveWhy_Sun : 0)
            | (HiddenTexturesChanged || LightTexturesChanged || UiTexturesChanged || FocusTexturesChanged
                ? 1u << AdaptiveWhy_Textures : 0);
        u32 why = divisor > 1 ? AdaptiveSkipGuards(gpu, keep, captured, drawWhy) : 0;
        bool canSkip = divisor > 1 && why == 0;
        u32 refusedBefore = gpu.Adaptive3DCount.Refused;
        bool draw = Cadence.Decide(divisor, changed, AdaptiveStale, canSkip, gpu.Adaptive3DCount);
        if (gpu.Adaptive3DCount.Refused != refusedBefore)
            gpu.Adaptive3DCount.CountWhy(why);
        if (!draw)
        {
            if (textureChanged)
            {
                SkippedTextureDirty |= textureDirty;
                SkippedTextureChanged = true;
            }
            if (texPalChanged)
            {
                SkippedTexPalDirty |= texPalDirty;
                SkippedTexPalChanged = true;
            }
            AdaptiveStale = true;
#ifdef MELONADE_DEBUG_TOOLS
            if (Timers)
                Timers->Sec.Skipped++;
#endif
            return;
        }
    }
    AdaptiveStale = false;
    AdaptiveRenderNs = PaceNowNs();
    // the chunks of the renders left out before this one, uploaded with this frame's below
    if (SkippedTextureChanged)
    {
        textureDirty |= SkippedTextureDirty;
        textureChanged = true;
        SkippedTextureDirty.Clear();
        SkippedTextureChanged = false;
    }
    if (SkippedTexPalChanged)
    {
        texPalDirty |= SkippedTexPalDirty;
        texPalChanged = true;
        SkippedTexPalDirty.Clear();
        SkippedTexPalChanged = false;
    }

    TargetsChanged = false;
    SunDrawn = Sun;
    HiddenTexturesChanged = false;
    LightTexturesChanged = false;
    UiTexturesChanged = false;
    FocusTexturesChanged = false;
    // what this render's polygons find of the focus textures
    SceneFocus = {};
    SceneFocusArea = -1;

#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->BeginSet(GLTimerStats::Set_Render);
#endif
    GL_TIMER(Upload);

    if (keep)
        KeepColorBuffer();

    // GLTexProbe and GLTexCache: rebuild the programs only when a switch changed, else two compares.
    if (gpu.GLTexProbe != TexProbeAsked || gpu.GLTexCache != TexCacheAsked)
        UpdateRenderVariant(gpu);

    CurShaderID = -1;
    CurRenderMode = -1;

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, MainFramebuffer);

    ShaderConfig.uScreenSize[0] = ScreenW;
    ShaderConfig.uScreenSize[1] = ScreenH;
    ShaderConfig.uDispCnt = gpu.GPU3D.RenderDispCnt;

    WideFrame = TargetWidth != WideMelon::NativeWidth || gpu.GPU3D.RenderViewWidth != WideMelon::NativeWidth;
    // the target's columns left of native column 0 less the polygons' (and rows above DS line 0), in hi-res pixels
    WideXAdjust = (TargetLeft() - ((gpu.GPU3D.RenderViewWidth - WideMelon::NativeWidth) / 2 + gpu.GPU3D.RenderViewShiftX)) * 16;
    WideFrameY = TargetMargin != 0 || gpu.GPU3D.RenderViewMargin != 0;
    FrameMargin = gpu.GPU3D.RenderViewMargin;
    FrameTop = FrameMargin + gpu.GPU3D.RenderViewShiftY;
    WideYAdjust = (TargetTop() - FrameTop) * 16;
    // GLSeams: the most fraction bits, up to 4, that keep the largest position within the vertex's 16 bits.
    PosSub = (gpu.GLSeams & 1) != 0;
    PosGrow = (gpu.GLSeams & 2) != 0;
    PosFrac = 0;
    if (gpu.GLSeams & 3)
    {
        s64 maxHires = (WideFrame || WideFrameY)
            ? 0x3FFF + std::max({WideXAdjust, WideYAdjust, 0}) : 0x1FFF;
        while (PosFrac < 4 && ((maxHires * ScaleFactor) << (PosFrac + 1)) >> 4 <= 0xFFFF)
            PosFrac++;
    }
    ShaderConfig.uPosScale = 1.0f / (1 << PosFrac);
    ShadowMaskLineClear = gpu.ShadowMaskLineClear;
    ShadowMaskDepthTest = gpu.ShadowMaskDepthTest;
    EqualDepthMargin = gpu.EqualDepthMargin;
    GLTransSkip = gpu.GLTransSkip;
    EdgeSkip = gpu.GLEdgeSkip != 0;
    // GLEdgeMark: only for edge-marking frames and once a polygon is drawn opaque.
    EdgeMark = (gpu.GPU3D.RenderDispCnt & (1<<5)) ? std::clamp(gpu.GLEdgeMark, 0, 2) : 0;
    // GPU::GLEdgeFast: bit 1 only matters to mode 1's outlines
    EdgeFast = gpu.GLEdgeFast & 3;
    EdgeSet = (EdgeMark == 1 && (EdgeFast & 2) && !EdgeLinesFailed) ? EdgeLineShader : EdgeShader;
#ifdef MELONADE_DEBUG_TOOLS
    FailEdgeLines = (gpu.GLEdgeFast & 4) != 0;
#endif
    OpaqueBox[0] = OpaqueBox[1] = INT32_MAX;
    OpaqueBox[2] = OpaqueBox[3] = INT32_MIN;
    ClearFast = gpu.GLClearFast;
    // GLTransSkip bit 2: without the extension or a build, the frame draws as without the bit.
    FetchClear0 = (GLTransSkip & 4) && (gpu.GPU3D.RenderClearAttr1 & 0x001F0000) == 0 && PrepareFetchShaders();
    // GLNoDiscard: Z-buffer frames only, and not while SCENEFRAGS counting builds are in.
    NoDiscard = gpu.GLNoDiscard && gpu.GPU3D.RenderNumPolygons && !gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;
#ifdef MELONADE_DEBUG_TOOLS
    if (FragCounter) NoDiscard = false;
#endif
    if (NoDiscard) NoDiscard = PrepareNoDiscardShader();

    // debug: log the last frame's masks and shadows, its queries should be done by now
    if (NumShadowLogEntries) FlushShadowLog();
    ShadowLogActive = gpu.ShadowLogFrames > 0;
    if (ShadowLogActive) gpu.ShadowLogFrames--;
    ShadowLogFrame++;

    for (int i = 0; i < 32; i++)
    {
        u16 c = gpu.GPU3D.RenderToonTable[i];
        u32 r = c & 0x1F;
        u32 g = (c >> 5) & 0x1F;
        u32 b = (c >> 10) & 0x1F;

        ShaderConfig.uToonColors[i][0] = (float)r / 31.0;
        ShaderConfig.uToonColors[i][1] = (float)g / 31.0;
        ShaderConfig.uToonColors[i][2] = (float)b / 31.0;
    }

    for (int i = 0; i < 8; i++)
    {
        u16 c = gpu.GPU3D.RenderEdgeTable[i];
        u32 r = c & 0x1F;
        u32 g = (c >> 5) & 0x1F;
        u32 b = (c >> 10) & 0x1F;

        ShaderConfig.uEdgeColors[i][0] = (float)r / 31.0;
        ShaderConfig.uEdgeColors[i][1] = (float)g / 31.0;
        ShaderConfig.uEdgeColors[i][2] = (float)b / 31.0;
    }

    {
        u32 c = gpu.GPU3D.RenderFogColor;
        u32 r = c & 0x1F;
        u32 g = (c >> 5) & 0x1F;
        u32 b = (c >> 10) & 0x1F;
        u32 a = (c >> 16) & 0x1F;

        ShaderConfig.uFogColor[0] = (float)r / 31.0;
        ShaderConfig.uFogColor[1] = (float)g / 31.0;
        ShaderConfig.uFogColor[2] = (float)b / 31.0;
        ShaderConfig.uFogColor[3] = (float)a / 31.0;
    }

    for (int i = 0; i < 34; i++)
    {
        u8 d = gpu.GPU3D.RenderFogDensityTable[i];
        ShaderConfig.uFogDensity[i][0] = (float)d / 127.0;
    }

    ShaderConfig.uFogOffset = gpu.GPU3D.RenderFogOffset;
    ShaderConfig.uFogShift = gpu.GPU3D.RenderFogShift;

    glBindBuffer(GL_UNIFORM_BUFFER, ShaderConfigUBO);
    GLbitfield mapFlags = GL_MAP_WRITE_BIT | (gpu.GLBufOrphan ? GL_MAP_INVALIDATE_BUFFER_BIT : 0);
    void* unibuf = glMapBufferRange(GL_UNIFORM_BUFFER, 0, sizeof(ShaderConfig), mapFlags);
    bool ok = false;
    if (unibuf)
    {
        memcpy(unibuf, &ShaderConfig, sizeof(ShaderConfig));
        ok = glUnmapBuffer(GL_UNIFORM_BUFFER) != GL_FALSE;
    }
    if (!ok)
        glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(ShaderConfig), &ShaderConfig);

    // The fog pass and compositor rebind units 0 and 1 every frame, so rebind them here.
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, TexMemID);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, TexPalMemID);
    // GPU::GLTexCache: units 2 and 3, which the compositor rebinds too
    if (TexHeap)
    {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, TexHeapID);
        glActiveTexture(GL_TEXTURE3);
        glBindTexture(GL_TEXTURE_2D, TexPalLinearID);
        // GPU::GLTexCache 128: the color plane on unit 4, which the compositor rebinds too
        if (TexColorID)
        {
            glActiveTexture(GL_TEXTURE4);
            glBindTexture(GL_TEXTURE_2D, TexColorID);
        }
        glActiveTexture(GL_TEXTURE1);
    }

    if (textureChanged)
    {
        // TexMem is 1024 texels wide: one row is two dirty chunks of a texture slot
        constexpr u32 chunksPerRow = 1024 / VRAMDirtyGranularity;
        constexpr u32 numRows = sizeof(gpu.VRAMFlat_Texture) / 1024;

        glActiveTexture(GL_TEXTURE0);
        for (u32 row = 0; row < numRows; )
        {
            if (!AnyDirty(textureDirty, row*chunksPerRow, chunksPerRow)) { row++; continue; }

            u32 start = row;
            while (row < numRows && AnyDirty(textureDirty, row*chunksPerRow, chunksPerRow)) row++;

            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, start, 1024, row - start, GL_RED_INTEGER, GL_UNSIGNED_BYTE,
                &gpu.VRAMFlat_Texture[start * 1024]);
        }
    }

    if (texPalChanged)
    {
        // TexPalMem is 1024 texels wide: four dirty chunks a row, 8 rows per 16K slot, swizzled to RGB5_A1.
        constexpr u32 chunksPerRow = 2048 / VRAMDirtyGranularity;
        constexpr u32 numRows = 6 * 8;

        glActiveTexture(GL_TEXTURE1);
        for (u32 row = 0; row < numRows; )
        {
            if (!AnyDirty(texPalDirty, row*chunksPerRow, chunksPerRow)) { row++; continue; }

            u32 start = row;
            while (row < numRows && AnyDirty(texPalDirty, row*chunksPerRow, chunksPerRow)) row++;

            const u16* src = (const u16*)&gpu.VRAMFlat_TexPal[start * 2048];
            u16* dst = &TexPalConvBuffer[start * 1024];
            for (u32 j = 0; j < (row - start) * 1024; j++)
            {
                u16 value = src[j];

                u8 a = (value >> 15) & 0x1;
                u8 b = (value >> 10) & 0x1F;
                u8 g = (value >> 5) & 0x1F;
                u8 r = (value >> 0) & 0x1F;

                dst[j] = (r << 11) | (g << 6) | (b << 1) | a;
            }

            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, start, 1024, row - start, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, dst);
            // GLTexCache: the same words into TexPalLinear, where a 1024-entry row is four 256-entry rows.
            if (TexHeap)
            {
                glActiveTexture(GL_TEXTURE3);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 4 * start, 256, 4 * (row - start), GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, dst);
                glActiveTexture(GL_TEXTURE1);
            }
        }
    }

    glDisable(GL_SCISSOR_TEST);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);

    glViewport(0, 0, ScreenW, ScreenH);

    glDisable(GL_BLEND);
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(0xFF);

    // clear buffers
    // TODO: check whether 'clear polygon ID' affects translucent polyID
    // (for example when alpha is 1..30)
    GL_TIMER(Clear);
    {
        u32 polyid = (gpu.GPU3D.RenderClearAttr1 >> 24) & 0x3F;

        // FetchClear0 makes the clear stencil 0xBF so 0x7F is not read as translucent ID 63 in pass 3.
        GLint clearstencil = FetchClear0 ? 0xBF : 0xFF;
        glDepthFunc(GL_ALWAYS);
        glStencilFunc(GL_ALWAYS, clearstencil, 0xFF);
        glStencilOp(GL_REPLACE, GL_REPLACE, GL_REPLACE);

        bool cleardraw = true;
        if (gpu.GPU3D.RenderDispCnt & (1<<14))
        {
            // Clear bitmap: read from TexMem, tiled at native resolution, native x=0 at the native 256 columns of a wide target.
            glUseProgram(ClearShaderBitmap);

            int xorigin = TargetLeft();
            int xoff = ((int)((gpu.GPU3D.RenderClearAttr2 >> 16) & 0xFF) - xorigin) & 0xFF;
            // native y=0 at DS line 0, TargetTop() rows down a target with a margin
            int yoff = ((int)((gpu.GPU3D.RenderClearAttr2 >> 24) & 0xFF) - TargetTop()) & 0xFF;

            glUniform1i(ClearBitmapULoc[0], ScaleFactor);
            glUniform2i(ClearBitmapULoc[1], xoff, yoff);
            glUniform1ui(ClearBitmapULoc[2], polyid);
        }
        else if (ClearFast & 1)
        {
            // GLClearFast bit 0 (D1): the quad writes the same values as the shader outputs, so the bytes match.
            u32 r = gpu.GPU3D.RenderClearAttr1 & 0x1F;
            u32 g = (gpu.GPU3D.RenderClearAttr1 >> 5) & 0x1F;
            u32 b = (gpu.GPU3D.RenderClearAttr1 >> 10) & 0x1F;
            u32 fog = (gpu.GPU3D.RenderClearAttr1 >> 15) & 0x1;
            u32 a = (gpu.GPU3D.RenderClearAttr1 >> 16) & 0x1F;
            u32 z = ((gpu.GPU3D.RenderClearAttr2 & 0x7FFF) * 0x200) + 0x1FF;

            const GLfloat color[4] = {(float)b / 31.0f, (float)g / 31.0f, (float)r / 31.0f, (float)a / 31.0f};
            const GLfloat attr[4] = {(float)polyid / 63.0f, 0.0f, (float)fog, 0.0f};
            glClearBufferfv(GL_COLOR, 0, color);
            glClearBufferfv(GL_COLOR, 1, attr);
            glClearBufferfi(GL_DEPTH_STENCIL, 0, (float)z / 16777216.0f, clearstencil);
            cleardraw = false;
        }
        else
        {
            glUseProgram(ClearShaderPlain);

            u32 r = gpu.GPU3D.RenderClearAttr1 & 0x1F;
            u32 g = (gpu.GPU3D.RenderClearAttr1 >> 5) & 0x1F;
            u32 b = (gpu.GPU3D.RenderClearAttr1 >> 10) & 0x1F;
            u32 fog = (gpu.GPU3D.RenderClearAttr1 >> 15) & 0x1;
            u32 a = (gpu.GPU3D.RenderClearAttr1 >> 16) & 0x1F;
            u32 z = ((gpu.GPU3D.RenderClearAttr2 & 0x7FFF) * 0x200) + 0x1FF;


            glUniform4ui(ClearUniformLoc[0], r, g, b, a);
            glUniform1ui(ClearUniformLoc[1], z);
            glUniform1ui(ClearUniformLoc[2], polyid);
            glUniform1ui(ClearUniformLoc[3], fog);
        }

        if (cleardraw)
        {
            glBindBuffer(GL_ARRAY_BUFFER, ClearVertexBufferID);
            glBindVertexArray(ClearVertexArrayID);
            glDrawArrays(GL_TRIANGLES, 0, 2*3);
        }
    }
    GL_TIMER_END();

    if (gpu.GPU3D.RenderNumPolygons)
    {
        // render shit here
        int npolys = 0;
        int firsttrans = -1;
        bool texturing = (gpu.GPU3D.RenderDispCnt & (1<<0)) != 0;
        bool anyOpaqueDraw = false;
        if (TexList)
            TexList->Entries.clear();
        for (u32 i = 0; i < gpu.GPU3D.RenderNumPolygons; i++)
        {
            const Polygon* polygon = gpu.GPU3D.RenderPolygonRAM[i];
            if (polygon->Degenerate) continue;
            // Hidden textures' polygons are left out, light and UI ones marked, the focus one's biggest kept.
            bool light = false, ui = false;
            if (TexHashes) [[unlikely]]
            {
                u32 hash = texturing ? TexHashes->Hash(gpu.VRAMFlat_Texture, gpu.VRAMFlat_TexPal, polygon->TexParam, polygon->TexPalette) : 0;
                bool hidden = hash && HidesTexture(hash);
                ui = hash && !hidden && UiTexture(hash);
                light = hash && !hidden && !ui && LightsTexture(hash);
                bool focus = hash && !hidden && !ui && FocusTexture(hash);
                if (focus)
                    NoteFocus(polygon);
                if (TexList && hash)
                    ListTexture(polygon, hash, hidden, light, ui, focus);
                if (hidden)
                    continue;
            }

            SetupPolygon(&PolygonList[npolys], gpu.GPU3D.RenderPolygonRAM[i]);
            PolygonList[npolys].Light = light;
            PolygonList[npolys].Ui = ui;
            if (NoDiscard && NoDiscardClass(polygon, texturing) == NoDiscard_Yes)
                PolygonList[npolys].RenderKey |= RenderKey_NoDiscard;
            if (firsttrans < 0 && polygon->Translucent)
                firsttrans = npolys;
            // GPU::GLEdgeMark: what can set the edge flag, opaque and need-opaque polygons
            if (!polygon->IsShadowMask && (!polygon->Translucent || (polygon->Attr & 0x001F0000) == 0x001F0000))
                anyOpaqueDraw = true;

            npolys++;
        }
        NumFinalPolys = npolys;
        NumOpaqueFinalPolys = firsttrans;
        // GPU::GLNoDiscard bit 1 (R1 step 2): the textures that need a scan
        if (NoDiscard && (gpu.GLNoDiscard & 2))
            MarkScannedNoDiscard(gpu, texturing);
        // GPU::GLTexCache: the polygons whose texture the heap holds (or can decode now) read it
        if (TexCache && TexHeap)
        {
            // step 2: the twins with the old decode path, the first frame a polygon needs one
            if (AssignTexCache(gpu, texturing) && !PrepareFullShaders())
                TexCacheOff();
        }
        // GLEdgeMark 1: the edge-marking builds of this frame's opaque programs, settled by now.
        if (!anyOpaqueDraw || (EdgeMark != 0 && !PrepareEdgeShaders()))
            EdgeMark = 0;

        TagCamera = DepthWanted && gpu.GPU3D.RenderCamera.Valid ? gpu.GPU3D.RenderCamera.Index : GPU3D::NoSceneCamera;
        BuildPolygons(&PolygonList[0], npolys);
        BuildSunShadows(gpu, npolys);
        GL_TIMER(Upload);
        glBindBuffer(GL_ARRAY_BUFFER, VertexBufferID);
        glBufferSubData(GL_ARRAY_BUFFER, 0, NumVertices*7*4, VertexBuffer);
        if (EdgeMark != 0)
        {
            glBindBuffer(GL_ARRAY_BUFFER, EdgeInfoBufferID);
            glBufferSubData(GL_ARRAY_BUFFER, 0, NumVertices*4, EdgeInfoBuffer);
        }
        if (EdgeMark == 1 && EdgeSet == EdgeLineShader)
        {
            glBindBuffer(GL_ARRAY_BUFFER, EdgeLineBufferID);
            glBufferSubData(GL_ARRAY_BUFFER, 0, NumVertices*12*4, EdgeLineBuffer);
        }
        if (EdgeMark == 1)
        {
            // the outlines BuildPolygons made (BuildEdges), whole rows of EdgeTex
            glActiveTexture(GL_TEXTURE5);
            if (!EdgeTexID)
            {
                glGenTextures(1, &EdgeTexID);
                glBindTexture(GL_TEXTURE_2D, EdgeTexID);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
                glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
                glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, EdgeTexWidth, MaxEdges / EdgeTexWidth, 0, GL_RGBA, GL_FLOAT, nullptr);
            }
            else
                glBindTexture(GL_TEXTURE_2D, EdgeTexID);
            u32 rows = (NumEdges + EdgeTexWidth - 1) / EdgeTexWidth;
            if (rows)
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, EdgeTexWidth, rows, GL_RGBA, GL_FLOAT, EdgeData);
            glActiveTexture(GL_TEXTURE0);
        }

        // bind to access the index buffer
        glBindVertexArray(VertexArrayID);
        glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, NumIndices * 2, IndexBuffer);
        GL_TIMER_END();

        // VRAMFlat_Texture is what TexMem was just brought up to date from
        bool classify = (GLTransSkip & 2) != 0;
#ifdef MELONADE_DEBUG_TOOLS
        if (TransStats)
        {
            TransStats->Sec.Frames++;
            classify = true;
        }
#endif
        if (classify)
            ClassifyTransAlpha(gpu);
#ifdef MELONADE_DEBUG_TOOLS
        // after ClassifyTransAlpha, whose classes it reads (TransStats makes classify true)
        if (OpaqueStats)
            CountOpaqueR1(gpu);
#endif

#ifdef MELONADE_DEBUG_TOOLS
        if (FragCounter)
            FragCounter->Ring.BeginFrame(GLFragCounter::Binding, ScreenW * ScreenH);
#endif
        RenderSceneChunk(gpu.GPU3D, 0, 192);
        if (NumSunShadows)
            DrawSunShadows();
#ifdef MELONADE_DEBUG_TOOLS
        if (FragCounter)
        {
            // with a clear alpha of 0 RenderSceneChunk counted them already
            if ((gpu.GPU3D.RenderClearAttr1 & 0x001F0000) != 0)
                CountCoveredPixels();
            FragCounter->Ring.EndFrame();
        }
#endif
    }
    else
    {
        NumFinalPolys = 0;
        if (TexList)
            TexList->Entries.clear();
    }
    if (TexList)
        TexList->Frames++;

    if (DepthWanted)
        ResolveDepth(gpu.GPU3D);

    if (ClearFast & 2)
    {
        // GLClearFast bit 1 (D1): attr, depth and stencil are read only during the frame, so a tiled GPU need not store them.
        const GLenum attachments[2] = {GL_COLOR_ATTACHMENT1, GL_DEPTH_STENCIL_ATTACHMENT};
        glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, attachments);
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif
    if (ShadowLogActive) LogFrameStats(gpu.GPU3D);
}

void GLRenderer::Stop(const GPU& gpu)
{
    CurGLCompositor.Stop(gpu);
    EarlyCapture = false;
}

void GLRenderer::PrepareCaptureFrame()
{
    ReadBackCaptureFrame(PixelbufferID);
}

// The downscale target is only read back, so the early readback writing it changes nothing a capture sees.
void GLRenderer::ReadBackCaptureFrame(GLuint pixelBuffer) noexcept
{
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
    {
        Timers->BeginSet(GLTimerStats::Set_Capture);
        Timers->Begin(GLPass::Capture);
    }
#endif
    glBindFramebuffer(GL_READ_FRAMEBUFFER, MainFramebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, DownscaleFramebuffer);
    GLenum bufferAttachment = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &bufferAttachment);
    // The game sees only the native 256, so capture and GetLine read back the native 256 and 192 rows.
    int captureX = TargetLeft() * ScaleFactor;
    int captureY = TargetTop() * ScaleFactor;
    glBlitFramebuffer(captureX, captureY, captureX + WideMelon::NativeWidth * ScaleFactor, captureY + 192 * ScaleFactor,
                      0, 0, 256, 192, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    glBindBuffer(GL_PIXEL_PACK_BUFFER, pixelBuffer);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, DownscaleFramebuffer);
    glReadPixels(0, 0, 256, 192, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif
}

void GLRenderer::FlushCommands()
{
    glFlush();
}

void GLRenderer::DropPaceFences() noexcept
{
    for (int i = 0; i < PaceFenceCount; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount = 0;
}

// the oldest count fences are done with
void GLRenderer::PopPaceFences(int count) noexcept
{
    for (int i = 0; i < count; i++)
        glDeleteSync(PaceFences[i]);
    PaceFenceCount -= count;
    std::copy(PaceFences + count, PaceFences + count + PaceFenceCount, PaceFences);
    std::copy(PaceFenceNs + count, PaceFenceNs + count + PaceFenceCount, PaceFenceNs);
}

// A fence still unsignaled this long after it was made (paused or stuck GPU) holds nothing.
static constexpr s64 PaceStaleNs = 500000000;

// GLPace drops finished fences in order and logs once a second; a failed poll counts as done.
void GLRenderer::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.GLPace == 0)
    {
        DropPaceFences();
        return;
    }

    s64 now = PaceNowNs();
    int done = 0;
    while (done < PaceFenceCount)
    {
        bool signaled = glClientWaitSync(PaceFences[done], 0, 0) != GL_TIMEOUT_EXPIRED;
        if (!signaled && now - PaceFenceNs[done] < PaceStaleNs)
            break;
        PaceLog.Stale += !signaled;
        done++;
    }
    PopPaceFences(done);
    PaceLog.MaxPending = std::max(PaceLog.MaxPending, PaceFenceCount);

    // Debug only (glpace), once a second: frames, waits, wait_ms, maxwait_ms, timeouts, stale, maxpending.
    if (!gpu.GLPaceLog)
        return;
    if (PaceLog.StartNs == 0)
        PaceLog.StartNs = now;
    if (now - PaceLog.StartNs >= 1000000000)
    {
        Platform::Log(Platform::LogLevel::Info, "GLPACE mode=%d frames=%u waits=%u wait_ms=%.1f maxwait_ms=%.1f "
            "timeouts=%u stale=%u maxpending=%d\n",
            gpu.GLPace, PaceLog.Frames, PaceLog.Waits, PaceLog.WaitNs / 1e6, PaceLog.MaxWaitNs / 1e6,
            PaceLog.Timeouts, PaceLog.Stale, PaceLog.MaxPending);
        PaceLog = {};
        PaceLog.StartNs = now;
    }
}

// GLPace holds the emulator thread until at most one earlier frame is unfinished, 100 ms at most.
void GLRenderer::WaitForPace() noexcept
{
    s64 start = PaceNowNs();
    s64 deadline = start + 100000000;
    GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
    PaceLog.Waits++;
    while (PaceFenceCount > 1)
    {
        s64 now = PaceNowNs();
        s64 staleAt = PaceFenceNs[0] + PaceStaleNs;
        if (now >= staleAt)
        {
            PopPaceFences(1);
            PaceLog.Stale++;
            continue;
        }
        if (now >= deadline)
        {
            PaceLog.Timeouts++;
            break;
        }

        GLenum result = glClientWaitSync(PaceFences[0], flags, (GLuint64)(std::min(deadline, staleAt) - now));
        flags = 0;
        if (result != GL_TIMEOUT_EXPIRED)
            PopPaceFences(1);
    }
    s64 waited = PaceNowNs() - start;
    PaceLog.WaitNs += waited;
    PaceLog.MaxWaitNs = std::max(PaceLog.MaxWaitNs, waited);
}

// Returns each failing guard as an AdaptiveWhy_* bit, 0 when the render can be left out; mirrors ComputeRenderer::CanSkipForPace.
u32 GLRenderer::AdaptiveSkipGuards(const GPU& gpu, bool keep, bool captured, u32 drawWhy) const noexcept
{
    u32 captureCnt = gpu.GPU2D_A.CaptureCnt;
    bool captureArmed = (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
    u32 why = drawWhy;
    if (gpu.VCount != 215 || AdaptiveRedraw)
        why |= 1u << AdaptiveWhy_Line;
    if (DepthWanted)
        why |= 1u << AdaptiveWhy_DepthWanted;
    if (keep)
        why |= 1u << AdaptiveWhy_Keep;
    if (captured)
        why |= 1u << AdaptiveWhy_Captured;
    if (captureArmed)
        why |= 1u << AdaptiveWhy_CaptureArmed;
    if (!gpu.GPU3D.CanHalfCameraSkipRender())
        why |= 1u << AdaptiveWhy_HalfCam;
    if (PaceNowNs() - AdaptiveRenderNs >= 500000000)
        why |= 1u << AdaptiveWhy_Old;
    return why;
}

// A render adaptive 3D left out, drawn after all from the state latched at VBlank.
void GLRenderer::RedrawSkippedFrame(GPU& gpu)
{
    if (!AdaptiveStale)
        return;

    AdaptiveRedraw = true;
    RenderFrame(gpu);
    AdaptiveRedraw = false;
}

// Reset or savestate load: nothing to redraw; keep the left-out chunks for the next render's upload.
void GLRenderer::ResetAdaptive() noexcept
{
    AdaptiveStale = false;
    CapturedSinceRender = false;
    Cadence.Reset();
}

void GLRenderer::Blit(const GPU& gpu)
{
    // GLPace: the frame before the last must be done before this compositor is queued.
    if (gpu.GLPace != 0 || PaceFenceCount != 0)
        UpdatePace(gpu);
    // GPU::Adaptive3D: an earlier frame still unfinished means the GPU is behind
    gpu.Adaptive3DCount.Late += PaceFenceCount >= 1;
    if (gpu.GLPace != 0 && PaceFenceCount >= 2)
        WaitForPace();

#ifdef MELONADE_DEBUG_TOOLS
    // the compositor's GPU timers, which it starts through BeginGPUTimer
    if (Timers)
        Timers->BeginSet(GLTimerStats::Set_Blit);
#endif
    CurGLCompositor.RenderFrame(gpu, *this);
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->EndSet();
#endif

    // GLPace fence for this frame; not flushed here, the frontend's frame-end flush sends it.
    if (gpu.GLPace != 0)
    {
        if (PaceFenceCount == MaxPaceFences)
            PopPaceFences(1);
        PaceFences[PaceFenceCount] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        PaceFenceNs[PaceFenceCount++] = PaceNowNs();
        PaceLog.Frames++;
    }

    // The compositor and its hi-res capture pass were the last to read the kept frame; GL orders them before the next render.
    if (KeptColorTex)
    {
        SpareColorTex = KeptColorTex;
        KeptColorTex = 0;
    }
    if (KeptDepthOutTex)
    {
        SpareDepthOutTex = KeptDepthOutTex;
        KeptDepthOutTex = 0;
    }
    KeptDepthOutValid = false;
    KeptDepthOutCamera = {};
}

// BlitAfterReadback: line 0's readback into the early buffer, cleared by anything that changes the frame.
void GLRenderer::PrepareEarlyCaptureFrame()
{
    ReadBackCaptureFrame(EarlyPixelbufferID);
    EarlyCapture = true;
}

// At line 0 with use, the early buffer and GetLine's swap; otherwise GetLine's stays.
bool GLRenderer::TakeEarlyCaptureFrame(bool use)
{
    // this frame reads the 3D back, here or with the PrepareCaptureFrame that follows
    CapturedSinceRender |= use;

    bool early = use && EarlyCapture;
    EarlyCapture = false;
    if (early)
        std::swap(PixelbufferID, EarlyPixelbufferID);
    return early;
}

void GLRenderer::SetOutputTexture(int buffer, u32 texture)
{
    CurGLCompositor.SetOutputTexture(buffer, (GLuint) texture);
}

void GLRenderer::BindOutputTexture(int buffer)
{
    CurGLCompositor.BindOutputTexture(buffer);
}

void GLRenderer::SetOutputDepthTexture(int buffer, u32 texture)
{
    DepthWanted = texture != 0;
    CurGLCompositor.SetOutputDepthTexture(buffer, (GLuint) texture);
}

bool GLRenderer::SetupAccelDepth(DepthCamera& camera)
{
    // the depth of the frame SetupAccelFrame binds
    GLuint texture = KeptColorTex ? (KeptDepthOutValid ? KeptDepthOutTex : 0) : (DepthOutValid ? DepthOutTex : 0);
    if (!texture)
        return false;
    glBindTexture(GL_TEXTURE_2D, texture);
    camera = KeptColorTex ? KeptDepthOutCamera : DepthOutCamera;
    return true;
}

void GLRenderer::SavestateLoaded()
{
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    // line 0 reads back MainFramebuffer again, as it did before the early readback
    EarlyCapture = false;
    ResetAdaptive();
    // Nothing to do: the load ends in ResetVRAMCache, so every texture and palette chunk counts as changed.
}

u32* GLRenderer::GetLine(int line)
{
    int stride = 256;

    if (line == 0)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, PixelbufferID);
        u8* data = (u8*)glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, 4 * stride * 192, GL_MAP_READ_BIT);
        if (data) memcpy(&Framebuffer[stride*0], data, 4*stride*192);
        glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    }

    u64* ptr = (u64*)&Framebuffer[stride * line];
    for (int i = 0; i < stride; i+=2)
    {
        // Data is in BGRA format but we need to convert it to RGBA
        u64 redBits = (*ptr & 0x000000FC000000FC) << 16;
        u64 blueBits = (*ptr & 0x00FC000000FC0000) >> 16;

        u64 rgb = (*ptr & 0x0000FC000000FC00) | redBits | blueBits;
        u64 a = *ptr & 0xF8000000F8000000;

        *ptr++ = (rgb >> 2) | (a >> 3);
    }

    return &Framebuffer[stride * line];
}

void GLRenderer::SetupAccelFrame()
{
    // the 3D frame of the Blit's own frame, kept while the next one is drawn (see KeepFrameForBlit)
    glBindTexture(GL_TEXTURE_2D, KeptColorTex ? KeptColorTex : ColorBufferTex);
}

// Debug only (GLTimers): the compositor's parts in the Blit's set.
void GLRenderer::BeginGPUTimer(int pass)
{
#ifdef MELONADE_DEBUG_TOOLS
    static_assert(GLPass::Count - GLPass::Comp == ComputePass::Count - ComputePass::FirstBlit,
                  "GLPass has ComputePass's compositor parts, in the same order");
    if (Timers)
        Timers->Begin(pass >= ComputePass::FirstBlit && pass < ComputePass::Count
                      ? GLPass::Comp + (pass - ComputePass::FirstBlit) : GLPass::CompExtra);
#endif
}

void GLRenderer::EndGPUTimer()
{
#ifdef MELONADE_DEBUG_TOOLS
    if (Timers)
        Timers->End();
#endif
}

// Debug only (Hash3DLogging): downscale MainFramebuffer like the capture readback and hash it.
void GLRenderer::QueueHash3D(GPU& gpu, u32 frame)
{
#ifdef MELONADE_DEBUG_TOOLS
    if (!Hash3D)
        Hash3D = std::make_unique<Hash3DReadback>(true);

    GLint readFB = 0, drawFB = 0;
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFB);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFB);
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (scissor)
        glDisable(GL_SCISSOR_TEST);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, MainFramebuffer);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, DownscaleFramebuffer);
    GLenum bufferAttachment = GL_COLOR_ATTACHMENT0;
    glDrawBuffers(1, &bufferAttachment);
    int captureX = TargetLeft() * ScaleFactor;
    int captureY = TargetTop() * ScaleFactor;
    glBlitFramebuffer(captureX, captureY, captureX + WideMelon::NativeWidth * ScaleFactor, captureY + 192 * ScaleFactor,
                      0, 0, 256, 192, GL_COLOR_BUFFER_BIT, GL_NEAREST);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, DownscaleFramebuffer);
    Hash3D->Queue(frame);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)readFB);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)drawFB);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
#endif
}

#ifdef MELONADE_DEBUG_TOOLS
// At each RenderFrame while GLTimers or SceneStats 2 is on: make, drop or read the stats.
void GLRenderer::UpdateDebugStats(const GPU& gpu)
{
    int mode = (gpu.GLTimers == 1 || gpu.GLTimers == 2) ? gpu.GLTimers : 0;
    if (!Timers || Timers->Mode != mode)
    {
        Timers.reset();
        if (mode != 0)
            Timers = std::make_unique<GLTimerStats>(mode);
    }

    if (gpu.SceneStats == 2 && !FragCountTried)
    {
        FragCountTried = true;
        SetupFragCount();
    }

    s64 now = GLStatsNowNs();
    if (Timers)
        Timers->FrameStart(now, ScaleFactor);
    if (FragCounter)
        FragCounter->FrameStart(now);
}

// SceneStats 2: rebuild the render programs as counting builds; needs fragment-shader SSBOs GLES may omit.
void GLRenderer::SetupFragCount()
{
    GLint fragmentBlocks = 0, bindings = 0;
    glGetIntegerv(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, &fragmentBlocks);
    glGetIntegerv(GL_MAX_SHADER_STORAGE_BUFFER_BINDINGS, &bindings);
    if (fragmentBlocks < 1 || bindings < 1)
    {
        Platform::Log(Platform::LogLevel::Warn, "SCENEFRAGS: no SSBOs in fragment shaders here (GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS=%d, "
            "bindings=%d), scenestats 2 runs as 1\n", fragmentBlocks, bindings);
        return;
    }

    GLuint cover = 0, coverAlpha = 0;
    if (!OpenGL::CompileVertexFragmentProgram(cover, kCoverVS, kCoverFS, "CoverShader", {{"vPosition", 0}}, {{"oColor", 0}}))
    {
        Platform::Log(Platform::LogLevel::Warn, "SCENEFRAGS: the cover program didn't build, scenestats 2 runs as 1\n");
        return;
    }
    if (!OpenGL::CompileComputeProgram(coverAlpha, kCoverAlphaCS, "CoverAlphaShader"))
    {
        glDeleteProgram(cover);
        Platform::Log(Platform::LogLevel::Warn, "SCENEFRAGS: the alpha cover program didn't build, scenestats 2 runs as 1\n");
        return;
    }

    GLuint normal[2] = { RenderShader[0], RenderShader[1] };
    if (!BuildRenderShader(false, true))
    {
        glDeleteProgram(cover);
        glDeleteProgram(coverAlpha);
        Platform::Log(Platform::LogLevel::Warn, "SCENEFRAGS: the counting render programs didn't build, scenestats 2 runs as 1\n");
        return;
    }
    if (!BuildRenderShader(true, true))
    {
        // back to the normal Z-buffer one
        glDeleteProgram(RenderShader[0]);
        BuildRenderShader(false, false);
        glDeleteProgram(normal[0]);
        glDeleteProgram(cover);
        glDeleteProgram(coverAlpha);
        Platform::Log(Platform::LogLevel::Warn, "SCENEFRAGS: the counting render programs didn't build, scenestats 2 runs as 1\n");
        return;
    }
    glDeleteProgram(normal[0]);
    glDeleteProgram(normal[1]);
    // The framebuffer fetch builds are made again as counting builds when next needed.
    glDeleteProgram(RenderShader[2]);
    glDeleteProgram(RenderShader[3]);
    RenderShader[2] = RenderShader[3] = 0;
    FragPassLoc[2] = FragPassLoc[3] = -1;
    // The same for the twins and the edge-marking builds.
    DropFullShaders();
    DropEdgeShaders();
    FetchShadersTried = false;
    CurShaderID = -1;
    CurRenderMode = -1;

    CoverShader = cover;
    CoverAlphaShader = coverAlpha;
    CoverAlphaSizeLoc = glGetUniformLocation(coverAlpha, "uSize");
    glUseProgram(coverAlpha);
    glUniform1i(glGetUniformLocation(coverAlpha, "uColor"), 3);
    FragCounter = std::make_unique<GLFragCounter>();
    Platform::Log(Platform::LogLevel::Info, "SCENEFRAGS: counting fragments with an atomic per fragment, which slows the renderer down\n");
}

// the counter the render programs add to from here on, set in both
void GLRenderer::SetFragPass(int pass)
{
    for (int i = 0; i < NumRenderShaders; i++)
    {
        if (RenderShader[i] && FragPassLoc[i] >= 0)
            glProgramUniform1i(RenderShader[i], FragPassLoc[i], pass);
    }
}

// After the last draw: count the pixels whose stencil a polygon wrote, leaving state as found.
void GLRenderer::CountCoveredPixels()
{
    GLboolean colorMask[2][4];
    glGetBooleani_v(GL_COLOR_WRITEMASK, 0, colorMask[0]);
    glGetBooleani_v(GL_COLOR_WRITEMASK, 1, colorMask[1]);
    GLboolean depthMask = GL_TRUE;
    glGetBooleanv(GL_DEPTH_WRITEMASK, &depthMask);
    GLint depthFunc = 0, stencilFunc = 0, stencilRef = 0, stencilValueMask = 0, stencilWriteMask = 0;
    GLint stencilFail = 0, stencilDepthFail = 0, stencilPass = 0, program = 0, vertexArray = 0;
    glGetIntegerv(GL_DEPTH_FUNC, &depthFunc);
    glGetIntegerv(GL_STENCIL_FUNC, &stencilFunc);
    glGetIntegerv(GL_STENCIL_REF, &stencilRef);
    glGetIntegerv(GL_STENCIL_VALUE_MASK, &stencilValueMask);
    glGetIntegerv(GL_STENCIL_WRITEMASK, &stencilWriteMask);
    glGetIntegerv(GL_STENCIL_FAIL, &stencilFail);
    glGetIntegerv(GL_STENCIL_PASS_DEPTH_FAIL, &stencilDepthFail);
    glGetIntegerv(GL_STENCIL_PASS_DEPTH_PASS, &stencilPass);
    glGetIntegerv(GL_CURRENT_PROGRAM, &program);
    glGetIntegerv(GL_VERTEX_ARRAY_BINDING, &vertexArray);
    GLboolean depthTest = glIsEnabled(GL_DEPTH_TEST);
    GLboolean stencilTest = glIsEnabled(GL_STENCIL_TEST);

    glColorMaski(0, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glColorMaski(1, GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glDepthMask(GL_FALSE);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_NOTEQUAL, 0x7F, 0x7F);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glStencilMask(0);

    glUseProgram(CoverShader);
    glBindVertexArray(ClearVertexArrayID);
    glDrawArrays(GL_TRIANGLES, 0, 2*3);

    glColorMaski(0, colorMask[0][0], colorMask[0][1], colorMask[0][2], colorMask[0][3]);
    glColorMaski(1, colorMask[1][0], colorMask[1][1], colorMask[1][2], colorMask[1][3]);
    glDepthFunc(depthFunc);
    glDepthMask(depthMask);
    glStencilFunc(stencilFunc, stencilRef, stencilValueMask);
    glStencilOp(stencilFail, stencilDepthFail, stencilPass);
    glStencilMask(stencilWriteMask);
    if (!depthTest)
        glDisable(GL_DEPTH_TEST);
    if (!stencilTest)
        glDisable(GL_STENCIL_TEST);
    glUseProgram(program);
    glBindVertexArray(vertexArray);
}

// With clear alpha 0, before fog: count color-target pixels with alpha, leaving state as found.
void GLRenderer::CountCoveredByAlpha()
{
    GLint program = 0, activeTexture = 0, texture = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &program);
    glGetIntegerv(GL_ACTIVE_TEXTURE, &activeTexture);
    glActiveTexture(GL_TEXTURE3);
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &texture);

    glBindTexture(GL_TEXTURE_2D, ColorBufferTex);
    glUseProgram(CoverAlphaShader);
    glUniform2i(CoverAlphaSizeLoc, ScreenW, ScreenH);
    glDispatchCompute((ScreenW + 15) / 16, (ScreenH + 15) / 16, 1);

    glBindTexture(GL_TEXTURE_2D, (GLuint)texture);
    glActiveTexture((GLenum)activeTexture);
    glUseProgram(program);
    CurShaderID = -1;
    CurRenderMode = -1;
}
#endif

}
