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

// GLRenderer's render program variants: building, choosing and dropping them

#include "GPU3D_OpenGL.h"

#include <stdio.h>
#include <string.h>
#include <string>

#include "GPU.h"
#include "GPU3D_OpenGL_shaders.h"
#include "Platform.h"

namespace melonDS
{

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
    // Adreno allocates the 16 MB at the first upload, too slow for a 3D frame, so upload a texel now
    const u8 texel[4] = {};
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, texel);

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

}
