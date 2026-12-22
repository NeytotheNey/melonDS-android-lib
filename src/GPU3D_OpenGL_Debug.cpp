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

// GLRenderer's debug output: the shadow log, GPU timers, 3D hashes and fragment counters

#include "GPU3D_OpenGL.h"

#include <stdio.h>
#include <algorithm>

#include "GPU.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_OpenGL_shaders.h"
#include "Platform.h"
#include "WideMelon.h"

namespace melonDS
{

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
