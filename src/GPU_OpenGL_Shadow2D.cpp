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

#include "GPU_OpenGL.h"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "GPU.h"
#include "GPU3D_ComputeStats.h"
#include "GPU_Shadow2D.h"
#include "Platform.h"
#include "GPU_OpenGL_shaders.h"
#include "GPU_OpenGL_Shadow2DShaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

std::string GLCompositor::Shadow2DFS(int variant)
{
    std::string fs = std::string(kCompositorFS_Nearest_Head) + kCompositePixelFS + kCompositorFS_Nearest_Main
                   + kShadow2DMemFS + kShadow2DFS_Main;
    static const char* const defines[Shadow2DPrograms] = {
        "#define SHADOW2D\n",
        "#define WIDE\n#define SHADOW2D\n",
        "#define SHADOW2D\n#define SHADOW2D_PLANES\n",
        "#define WIDE\n#define SHADOW2D\n#define SHADOW2D_PLANES\n",
        "#define SHADOW2D\n#define SHADOW2D_AFFINE\n",
        "#define WIDE\n#define SHADOW2D\n#define SHADOW2D_AFFINE\n",
    };
    // after the #version line, as in PrepareWide
    fs.insert(fs.find('\n') + 1, defines[variant]);
    return fs;
}

std::string GLCompositor::Shadow2DObjFS()
{
    return std::string(kShadow2DObjFS_Head) + kShadow2DMemFS + kShadow2DObjFS_Main;
}

bool GLCompositor::MayDrawShadow2D(const GPU& gpu, int backbuf) const noexcept
{
    const Shadow2DRecorder* rec = gpu.Shadow2D.get();
    if (!rec)
        return false;
    // Mode 3 with no layer past the edge draws nothing
    if (!rec->MayDraw() && !rec->Logging)
        return false;
    // Mode 1 at 256 columns draws only lines with a sharper rotated BG (R_Policy); the rest counts as may draw.
    if (rec->Mode != 1 || rec->Logging || ViewWidth != 256 || !gpu.Framebuffer[backbuf][0] || !gpu.Framebuffer[backbuf][1])
        return true;
    if (Scale < 2)
        return false;
    for (int half = 0; half < 2; half++)
    {
        const u32* blocks = &gpu.Framebuffer[backbuf][half][GPU2D::AccelShadowStateStart];
        for (int line = 0; line < 192; line++)
        {
            if (Shadow2D::HiresBGs(&blocks[line * GPU2D::ShadowStateWords]))
                return true;
        }
    }
    return false;
}

int GLCompositor::PrepareShadow2D(const GPU& gpu, int backbuf, bool hasFramebuffers, bool hiresDisplay, bool ctrlCopied) noexcept
{
    using namespace Shadow2D;

    Shadow2DRecorder* rec = gpu.Shadow2D.get();
    Shadow.DrawnLines = 0;
    Shadow.HiresLines = 0;
    if (!rec)
    {
        FreeShadow2DTextures();
        return 0;
    }
    if (!hasFramebuffers || !In->Shadow2D)
        return 0;

    // the sprite runs are closed at line 192 already, unless a VCount write skipped it
    rec->Finalize();

    const bool wideView = ViewWidth != 256;
    Shadow.State.resize(384 * GPU2D::ShadowStateWords);
    Shadow.AffineDebug = rec->AffineDebug;
    // Affine composite only up to MaxSharpAffineScale (gpu2daffine -1 lifts it); above it lines draw as gpu2daffine 2 does.
    const bool sharp = rec->AffineDebug < 2 && (Scale <= MaxSharpAffineScale || rec->AffineDebug < 0);
    int drawn = 0, hiresLines = 0;
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            int outLine = half * 192 + line;
            const u32* block = &fb[GPU2D::AccelShadowStateStart + line * GPU2D::ShadowStateWords];
            u32* copy = &Shadow.State[outLine * GPU2D::ShadowStateWords];
            memcpy(copy, block, GPU2D::ShadowStateWords * sizeof(u32));

            u32 ctrl = ctrlCopied ? CtrlWords[outLine] : fb[line * (256*3 + 1) + 256*3];
            u32 reason = Shadow.Failed ? (u32)R_Failed : rec->LineReason(block);
            bool hiresShown = hiresDisplay && (ctrl & HiresDisplayFlag);
            bool held = ((WingHoldLines[outLine >> 5] >> (outLine & 31)) & 1) != 0;
            if (reason == R_None && hiresShown)
                reason = R_Hires;
            if (reason == R_None && held)
                reason = R_Held;
            // A wide line before a memory change, or with an affine sprite, draws wings only, so a Gen 4 battle background doesn't blink.
            bool wingsOnly = (reason == R_MemChanged || reason == R_RotSprite || reason == R_Mosaic) && wideView && (block[W_Flags] & F_Wide)
                && !held && !hiresShown && !Shadow.Failed && rec->LineReason(block, true, true) == R_None;
            if (wingsOnly)
                reason = R_None;
            // With WideWings the wide lines leave the middle to the CPU: the map copy has entries the game doesn't (WideMap)
            if (reason == R_None && wideView && rec->WideWings && (block[W_Flags] & F_UnitB) == rec->WideUnit && (block[W_Flags] & F_Wide))
                wingsOnly = true;
            u32 hires = Scale >= 2 && !wingsOnly ? HiresBGs(block) : 0;
            if (reason == R_None && rec->Mode == 1 && !hires && !(wideView && (block[W_Flags] & F_Wide)))
                reason = R_Policy;
            // Mode 3 draws just the lines with a layer past the edge, rotated BGs at native pixels as the CPU has them.
            if (reason == R_None && rec->Mode == 3 && !(wideView && (block[W_Flags] & F_Wide)))
                reason = R_Policy;
            if (reason != R_None || !sharp || rec->Mode == 3)
                hires = 0;

            copy[W_Flags] = (copy[W_Flags] & ~(F_Drawn | F_WingsOnly | (0x3u << F_HiresShift)))
                | (reason == R_None ? F_Drawn : 0) | (wingsOnly ? F_WingsOnly : 0) | (hires << F_HiresShift);
            // the compositor's own words over ones it doesn't read (WorkOutCarry fills them in)
            copy[W_CarryLeft] = 0;
            copy[W_CarryRight] = 0;
            if (rec->Logging)
                Shadow.LogReasons[reason]++;
            drawn += reason == R_None;
            hiresLines += hires != 0;
        }
    }

    // nothing to draw: the dirty pages wait for a frame that draws something
    if (!drawn)
        return 0;

    // the boxes carried past the edge, on unit A's screen when its lines ask for it (Wide_CarryBoxes)
    if (wideView)
    {
        for (int half = 0; half < 2; half++)
        {
            u32* copy = &Shadow.State[half * 192 * GPU2D::ShadowStateWords];
            const u32* mid = &copy[96 * GPU2D::ShadowStateWords];
            if (!(mid[W_Flags] & F_UnitB) && (mid[W_Wide] & Wide_CarryBoxes))
                rec->WorkOutCarry(gpu.Framebuffer[backbuf][half].get(), copy);
        }
    }
    if (!PrepareShadow2DResources() || !PrepareShadow2DProgram(wideView ? Shadow2DCompWide : Shadow2DComp)
        || !PrepareShadow2DProgram(wideView ? Shadow2DPlanesWide : Shadow2DPlanes)
        || (hiresLines && !PrepareShadow2DProgram(wideView ? Shadow2DAffineWide : Shadow2DAffine)))
    {
        Log(LogLevel::Error, "GPU2D: the shadow renderer couldn't be set up, staying on the CPU\n");
        Shadow.Failed = true;
        return 0;
    }

    BeginGPUTimer(ComputePass::CompShadowObj);
    Shadow.HiresLines = hiresLines;
    if (rec->Logging)
        Shadow.LogHiresLines += hiresLines;
    UploadShadow2D(gpu, *rec);
    RunShadow2DObj(*rec);
    // RenderFrame checks this frame (CheckShadow2D) by the same test
    RunShadow2DPlanes(rec->Check && (Shadow.CheckFrames % 30) == 0);
    Shadow.DrawnLines = drawn;
    return drawn;
}

bool GLCompositor::PrepareShadow2DResources() noexcept
{
    using namespace Shadow2D;

    if (!Shadow.MemTex)
    {
        Shadow.MemTex = MakeHiresTexture(GL_R32UI, 256, MemRows);
        Shadow.StateTex = MakeHiresTexture(GL_RGBA32UI, GPU2D::ShadowStateWords / 4, 384);
        Shadow.MemGeneration = 0;
    }

    if (Shadow.ObjW != ViewWidth)
    {
        glDeleteFramebuffers(1, &Shadow.ObjFB);
        glDeleteRenderbuffers(1, &Shadow.ObjDepth);
        glDeleteTextures(1, &Shadow.ObjTex);

        Shadow.ObjTex = MakeHiresTexture(GL_RG32UI, ViewWidth, ObjRows);
        glGenRenderbuffers(1, &Shadow.ObjDepth);
        glBindRenderbuffer(GL_RENDERBUFFER, Shadow.ObjDepth);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT16, ViewWidth, ObjRows);
        glBindRenderbuffer(GL_RENDERBUFFER, 0);

        GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
        glGenFramebuffers(1, &Shadow.ObjFB);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Shadow.ObjFB);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, Shadow.ObjTex, 0);
        glFramebufferRenderbuffer(GL_DRAW_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, Shadow.ObjDepth);
        glDrawBuffers(1, fbassign);
        bool complete = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        if (!complete)
            return false;
        Shadow.ObjW = ViewWidth;
    }

    if (Shadow.PlanesW != ViewWidth)
    {
        glDeleteFramebuffers(1, &Shadow.PlanesFB);
        glDeleteTextures(1, &Shadow.PlanesTex);
        glDeleteTextures(1, &Shadow.StackTex);

        Shadow.PlanesTex = MakeHiresTexture(GL_RGBA32UI, ViewWidth, 384);
        Shadow.StackTex = MakeHiresTexture(GL_RGBA32UI, ViewWidth, 384);
        GLenum fbassign[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
        glGenFramebuffers(1, &Shadow.PlanesFB);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Shadow.PlanesFB);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, Shadow.PlanesTex, 0);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, Shadow.StackTex, 0);
        glDrawBuffers(2, fbassign);
        bool complete = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0);
        if (!complete)
            return false;
        Shadow.PlanesW = ViewWidth;
        Shadow.PlanesTargets = 2;
    }

    if (!Shadow.InstanceBuffer)
    {
        glGenBuffers(1, &Shadow.InstanceBuffer);
        glGenVertexArrays(1, &Shadow.InstanceVAO);
        glGenBuffers(1, &Shadow.QuadBuffer);
        glGenVertexArrays(1, &Shadow.QuadVAO);

        glBindVertexArray(Shadow.QuadVAO);
        glBindBuffer(GL_ARRAY_BUFFER, Shadow.QuadBuffer);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 2 * sizeof(float), (void*)0);

        glBindVertexArray(Shadow.InstanceVAO);
        glBindBuffer(GL_ARRAY_BUFFER, Shadow.InstanceBuffer);
        for (GLuint i = 0; i < 3; i++)
        {
            glEnableVertexAttribArray(i);
            glVertexAttribDivisor(i, 1);
        }

        glBindVertexArray(CompVertexArrayID);
        glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    }

    if (!Shadow.ObjProgram)
    {
        GLuint shader {};
        if (!OpenGL::CompileVertexFragmentProgram(shader, kShadow2DObjVS, Shadow2DObjFS(), "Shadow2DObjShader",
                {{"iGeom", 0}, {"iSprite", 1}, {"iMisc", 2}}, {{"oObj", 0}}))
            return false;

        Shadow.ObjProgram = shader;
        Shadow.ObjWLoc = glGetUniformLocation(shader, "uObjW");
        Shadow.ObjWideOffsetLoc = glGetUniformLocation(shader, "uWideOffset");
        glUseProgram(shader);
        glUniform1i(glGetUniformLocation(shader, "MemTex"), Shadow2DMemUnit);
    }

    return true;
}

bool GLCompositor::PrepareShadow2DProgram(int variant) noexcept
{
    Shadow2DProgram& comp = Shadow.Comp[variant];
    if (comp.Program)
        return true;

    GLuint shader {};
    static const char* const names[Shadow2DPrograms] = {"Shadow2DShader", "Shadow2DShaderWide", "Shadow2DPlanesShader",
                                                        "Shadow2DPlanesShaderWide", "Shadow2DAffineShader",
                                                        "Shadow2DAffineShaderWide"};
    const bool planes = variant == Shadow2DPlanes || variant == Shadow2DPlanesWide;
    bool compiled = planes
        ? OpenGL::CompileVertexFragmentProgram(shader, kShadow2DVS, Shadow2DFS(variant), names[variant],
              {{"vPosition", 0}}, {{"oPlanes", 0}, {"oStack", 1}})
        : OpenGL::CompileVertexFragmentProgram(shader, kShadow2DVS, Shadow2DFS(variant), names[variant],
              {{"vPosition", 0}}, {{"oColor", 0}});
    if (!compiled)
        return false;

    comp.Program = shader;
    comp.ScaleLoc = glGetUniformLocation(shader, "u3DScale");
    comp.WideOffsetLoc = glGetUniformLocation(shader, "uWideOffset");
    comp.ObjOffsetLoc = glGetUniformLocation(shader, "uObjOffset");
    comp.WideMarginLoc = glGetUniformLocation(shader, "uWideMargin");
    comp.WideTopLoc = glGetUniformLocation(shader, "uWideTop");
    comp.WideWeatherLoc = glGetUniformLocation(shader, "uWideWeather");
    comp.AffineRefLoc = glGetUniformLocation(shader, "uAffineRef");
    comp.AffineRot2Loc = glGetUniformLocation(shader, "uAffineRot2");
    comp.AffineRot3Loc = glGetUniformLocation(shader, "uAffineRot3");
    comp.AffineLineLoc = glGetUniformLocation(shader, "uAffineLine");
    comp.AffineRowLoc = glGetUniformLocation(shader, "uAffineRow");
    comp.AffinePerLineLoc = glGetUniformLocation(shader, "uAffinePerLine");

    glUseProgram(shader);
    glUniform1i(glGetUniformLocation(shader, "ScreenTex"), 0);
    glUniform1i(glGetUniformLocation(shader, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(shader, "HeldWingsTex"), 2);
    glUniform1i(glGetUniformLocation(shader, "WingPlanesTex"), WingPlanesUnit);
    glUniform1i(glGetUniformLocation(shader, "HiresBankTex"), HiresBankUnit);
    glUniform1i(glGetUniformLocation(shader, "HiresStreamTex"), HiresStreamUnit);
    glUniform1i(glGetUniformLocation(shader, "MemTex"), Shadow2DMemUnit);
    glUniform1i(glGetUniformLocation(shader, "LineStateTex"), Shadow2DStateUnit);
    glUniform1i(glGetUniformLocation(shader, "ObjTex"), Shadow2DObjUnit);
    glUniform1i(glGetUniformLocation(shader, "PlanesTex"), Shadow2DPlanesUnit);
    // the affine composite doesn't read PlanesTex, so the stack goes on its unit
    glUniform1i(glGetUniformLocation(shader, "StackTex"), Shadow2DPlanesUnit);
    glUniform1i(glGetUniformLocation(shader, "WideWeatherTex"), WideWeatherUnit);
    return true;
}

// MemTex: everything after a reset, load or new compositor, else the pages written since the last upload, in multiples of 128 bytes.
void GLCompositor::UploadShadow2D(const GPU& gpu, Shadow2DRecorder& rec) noexcept
{
    using namespace Shadow2D;

    u64 bytes = 0;
    glActiveTexture(GL_TEXTURE0 + Shadow2DMemUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.MemTex);

    // the pages the last upload patched get their own bytes back
    for (u32 page = Shadow.PatchedStart; page < Shadow.PatchedEnd; page++)
        rec.Dirty[page >> 6] |= 1ull << (page & 63);
    Shadow.PatchedStart = Shadow.PatchedEnd = 0;

    bool full = Shadow.MemGeneration != rec.Generation;
    rec.ForEachUpload(gpu, full, [&](u32 x, u32 row, u32 width, u32 rows, const u8* source)
    {
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, row, width, rows, GL_RED_INTEGER, GL_UNSIGNED_INT, source);
        bytes += width * rows * 4;
    });
    Shadow.MemGeneration = rec.Generation;
    memset(rec.Dirty, 0, sizeof(rec.Dirty));

    if (!rec.WideMap.empty())
    {
        const u32 page = (rec.WideUnit ? Page_BBG : Page_ABG) + rec.WideMapStart / 512;
        const u32 pages = (u32)(rec.WideMap.size() * 2 / 512);
        std::vector<u16> patched(rec.WideMap.size());
        for (u32 i = 0; i < pages; i++)
            memcpy(&patched[i * 256], rec.PageSource(gpu, page + i), 512);
        for (size_t i = 0; i < patched.size(); i++)
        {
            if (rec.WideMapSet[i])
                patched[i] = rec.WideMap[i];
        }
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, page / 2, 256, pages / 2, GL_RED_INTEGER, GL_UNSIGNED_INT, patched.data());
        bytes += pages * 512;
        Shadow.PatchedStart = page;
        Shadow.PatchedEnd = page + pages;
    }

    glActiveTexture(GL_TEXTURE0 + Shadow2DStateUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.StateTex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, GPU2D::ShadowStateWords / 4, 384, GL_RGBA_INTEGER, GL_UNSIGNED_INT, Shadow.State.data());
    bytes += Shadow.State.size() * sizeof(u32);

    // the sprites, then the OBJ window sprites: the OBJ pass draws them all in one go
    size_t normal = rec.Sprites.size();
    size_t sprites = normal + rec.WindowSprites.size();
    if (sprites)
    {
        glBindBuffer(GL_ARRAY_BUFFER, Shadow.InstanceBuffer);
        glBufferData(GL_ARRAY_BUFFER, sprites * sizeof(Instance), nullptr, GL_STREAM_DRAW);
        if (normal)
            glBufferSubData(GL_ARRAY_BUFFER, 0, normal * sizeof(Instance), rec.Sprites.data());
        if (sprites > normal)
            glBufferSubData(GL_ARRAY_BUFFER, normal * sizeof(Instance), (sprites - normal) * sizeof(Instance), rec.WindowSprites.data());
        glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
        bytes += sprites * sizeof(Instance);
    }

    glActiveTexture(GL_TEXTURE0);
    Shadow.LogUploadBytes += bytes;
    Shadow.LogInstances += sprites;
}

// The OBJ pass: sprite instances into ObjTex, OBJ line pixels in R of rows 0-383 and the OBJ window in G of rows 384-767.
void GLCompositor::RunShadow2DObj(const Shadow2DRecorder& rec) noexcept
{
    using namespace Shadow2D;

    // ObjTex isn't read while it's drawn
    glActiveTexture(GL_TEXTURE0 + Shadow2DObjUnit);
    glBindTexture(GL_TEXTURE_2D, 0);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Shadow.ObjFB);
    // A new GPU timer query for the OBJ pass, so a tiler running passes out of order can't start one query after its end.
    BeginGPUTimer(ComputePass::CompShadowObj);
    glViewport(0, 0, Shadow.ObjW, ObjRows);
    glDisable(GL_BLEND);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_SCISSOR_TEST);
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    const GLuint zero[4] = {0, 0, 0, 0};
    const GLfloat farDepth = 1.0f;
    glClearBufferuiv(GL_COLOR, 0, zero);
    glClearBufferfv(GL_DEPTH, 0, &farDepth);

    size_t sprites = rec.Sprites.size() + rec.WindowSprites.size();
    if (sprites)
    {
        glUseProgram(Shadow.ObjProgram);
        glUniform1i(Shadow.ObjWLoc, Shadow.ObjW);
        glUniform1i(Shadow.ObjWideOffsetLoc, WingLeft());
        glBindVertexArray(Shadow.InstanceVAO);
        glBindBuffer(GL_ARRAY_BUFFER, Shadow.InstanceBuffer);
        glVertexAttribIPointer(0, 4, GL_INT, sizeof(Instance), (void*)offsetof(Instance, X));
        glVertexAttribIPointer(1, 4, GL_UNSIGNED_INT, sizeof(Instance), (void*)offsetof(Instance, FirstRow));
        glVertexAttribIPointer(2, 4, GL_UNSIGNED_INT, sizeof(Instance), (void*)offsetof(Instance, Index));

        // Lowest (priority, OAM index) wins, as SoftRenderer::DrawSpritePixel decides.
        glEnable(GL_DEPTH_TEST);
        glDepthFunc(GL_LESS);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, (GLsizei)sprites);

        glDisable(GL_DEPTH_TEST);
        glBindVertexArray(CompVertexArrayID);
        glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    }

    const GLenum depth = GL_DEPTH_ATTACHMENT;
    glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &depth);

    glActiveTexture(GL_TEXTURE0 + Shadow2DObjUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.ObjTex);
    glActiveTexture(GL_TEXTURE0);
}

// two triangles per stretch of a row a pass draws, per run of alike lines, into the output or PlanesTex; hires lines go in AffineQuads
void GLCompositor::BuildShadow2DQuads(bool planes) noexcept
{
    using namespace Shadow2D;
    static_assert(sizeof(AffineRun::Constants) == AffineWords * sizeof(u32), "a run holds PackAffineLine's words");
    constexpr size_t MaxAffineRuns = 8;

    Shadow.Quads.clear();
    Shadow.AffineQuads.clear();
    Shadow.AffineRuns.clear();
    const bool wideView = ViewWidth != 256;
    const int offset = WingLeft();
    const int scale = planes ? 1 : Scale;
    const float w = planes ? (float)ViewWidth : (float)ScreenW;
    const float h = planes ? 384.0f : (float)ScreenH;
    const u32 hiresMask = planes || Shadow.AffineDebug > 0 ? 0 : 0x3u << F_HiresShift;
    // a carried wing (control word bits 19-20) shows the middle's edge columns as drawn, so the shadow draws it with the middle
    auto carry = [&](int row) { return planes || !wideView ? 0u : (CtrlWords[row] >> 19) & 0x3u; };

    for (int half = 0; half < 2; half++)
    {
        const int firstRow = planes ? half * 192 : HalfLineRow(half);
        const size_t quadsBefore = Shadow.Quads.size(), affineBefore = Shadow.AffineQuads.size();
        const size_t runsBefore = Shadow.AffineRuns.size();
        for (int perLine = 0; perLine < 2; perLine++)
        {
            int line = 0;
            while (line < 192)
            {
                const u32* block = &Shadow.State[(half * 192 + line) * GPU2D::ShadowStateWords];
                u32 flags = block[W_Flags];
                if (!(flags & F_Drawn))
                {
                    line++;
                    continue;
                }

                bool wide = wideView && (flags & F_Wide);
                bool hires = (flags & hiresMask) != 0;
                u32 carried = carry(half * 192 + line);
                AffineRun run;
                u32 last[AffineWords];
                if (hires)
                {
                    PackAffineLine(block, flags, run.Constants);
                    memcpy(last, run.Constants, sizeof(last));
                    run.Row = half * 192 + line;
                    run.PerLine = perLine != 0;
                }
                int end = line + 1;
                while (end < 192)
                {
                    const u32* nextBlock = &Shadow.State[(half * 192 + end) * GPU2D::ShadowStateWords];
                    u32 next = nextBlock[W_Flags];
                    if (!(next & F_Drawn) || (wideView && (next & F_Wide)) != wide || ((next & hiresMask) != 0) != hires
                        || (next & F_WingsOnly) != (flags & F_WingsOnly) || carry(half * 192 + end) != carried
                        || ((nextBlock[W_Wide] ^ block[W_Wide]) & Wide_TrimEdges))
                        break;
                    if (hires && !perLine)
                    {
                        u32 constants[AffineWords];
                        PackAffineLine(nextBlock, next, constants);
                        if (!AffineRunContinues(last, constants))
                            break;
                        memcpy(last, constants, sizeof(last));
                    }
                    end++;
                }

                // the parts of the rows drawn (bit 0 left wing, 1 middle, 2 right wing), one quad per stretch
                const bool middle = planes || !(flags & F_WingsOnly);
                const bool left = (carried & 1u) ? middle : wide;
                const bool right = (carried & 2u) ? middle : wide;
                const u32 parts = (left ? 1u : 0u) | (middle ? 2u : 0u) | (right ? 4u : 0u);
                const int trim = !middle && (block[W_Wide] & Wide_TrimEdges) ? TrimColumns : 0;
                const float xs[4] = {0.0f, (float)((offset + trim) * scale), (float)((offset + 256 - trim) * scale), w};
                float y0 = (float)((firstRow + line) * scale);
                float y1 = (float)((firstRow + end) * scale);
                y0 = y0 / h * 2.0f - 1.0f;
                y1 = y1 / h * 2.0f - 1.0f;
                std::vector<float>& quads = hires ? Shadow.AffineQuads : Shadow.Quads;
                for (int part = 0; part < 3;)
                {
                    if (!(parts & (1u << part)))
                    {
                        part++;
                        continue;
                    }
                    int last = part;
                    while (last < 2 && (parts & (1u << (last + 1))))
                        last++;
                    float x0 = xs[part] / w * 2.0f - 1.0f;
                    float x1 = xs[last + 1] / w * 2.0f - 1.0f;
                    const float quad[12] = {x0, y0, x1, y0, x0, y1, x1, y0, x1, y1, x0, y1};
                    quads.insert(quads.end(), quad, quad + 12);
                    part = last + 1;
                }
                if (hires)
                    Shadow.AffineRuns.push_back(run);

                line = end;
            }

            // a draw a few lines: the screen again, its runs by the lines alone
            if (perLine || Shadow.AffineRuns.size() - runsBefore <= MaxAffineRuns)
                break;
            Shadow.Quads.resize(quadsBefore);
            Shadow.AffineQuads.resize(affineBefore);
            Shadow.AffineRuns.resize(runsBefore);
        }
    }
}

// The planes pass runs before the output is bound, so a tiled GPU doesn't store and load the output around it.
void GLCompositor::RunShadow2DPlanes(bool checked) noexcept
{
    BuildShadow2DQuads(true);

    // PlanesTex isn't read while drawn and the composite reads only texels this draws, so nothing needs loading first.
    glActiveTexture(GL_TEXTURE0 + Shadow2DPlanesUnit);
    glBindTexture(GL_TEXTURE_2D, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Shadow.PlanesFB);
    // the planes pass's own query, still cx_sobj (see RunShadow2DObj)
    BeginGPUTimer(ComputePass::CompShadowObj);
    // Draw both targets every frame, so the framebuffer state stays the same (the Adreno 640 drew lines black at 8x otherwise).
    const int targets = Shadow.AffineDebug >= 2 ? 1 : 2;
    if (Shadow.PlanesTargets != targets)
    {
        const GLenum buffers[2] = {GL_COLOR_ATTACHMENT0, targets == 2 ? (GLenum)GL_COLOR_ATTACHMENT1 : (GLenum)GL_NONE};
        glDrawBuffers(2, buffers);
        Shadow.PlanesTargets = targets;
    }
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glColorMaski(1, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    const GLenum colors[2] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    if (checked)
    {
        const GLuint sentinel[4] = {0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF, 0xDEADBEEF};
        glClearBufferuiv(GL_COLOR, 0, sentinel);
        glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &colors[1]);
    }
    else
        glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 2, colors);
    glViewport(0, 0, ViewWidth, 384);

    const Shadow2DProgram& comp = Shadow.Comp[ViewWidth != 256 ? Shadow2DPlanesWide : Shadow2DPlanes];
    glUseProgram(comp.Program);
    glUniform1i(comp.WideOffsetLoc, WingLeft());
    glUniform1i(comp.ObjOffsetLoc, WingLeft());
    glActiveTexture(GL_TEXTURE0 + Shadow2DMemUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.MemTex);
    glActiveTexture(GL_TEXTURE0 + Shadow2DStateUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.StateTex);

    glBindVertexArray(Shadow.QuadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, Shadow.QuadBuffer);
    glBufferData(GL_ARRAY_BUFFER, Shadow.Quads.size() * sizeof(float), Shadow.Quads.data(), GL_STREAM_DRAW);
    glDrawArrays(GL_TRIANGLES, 0, (GLsizei)(Shadow.Quads.size() / 2));

    glBindVertexArray(CompVertexArrayID);
    glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    glActiveTexture(GL_TEXTURE0 + Shadow2DPlanesUnit);
    glBindTexture(GL_TEXTURE_2D, Shadow.PlanesTex);
    glActiveTexture(GL_TEXTURE0);
}

// The composite pass over the output just drawn: the composite over its row runs, then the affine composite over each hires run.
void GLCompositor::RunShadow2D(int backbuf) noexcept
{
    using namespace Shadow2D;

    const bool wideView = ViewWidth != 256;
    BuildShadow2DQuads(false);
    const size_t plain = Shadow.Quads.size();
    if (plain == 0 && Shadow.AffineQuads.empty())
        return;
    Shadow.Quads.insert(Shadow.Quads.end(), Shadow.AffineQuads.begin(), Shadow.AffineQuads.end());

    BeginGPUTimer(ComputePass::CompShadow);
    glBindVertexArray(Shadow.QuadVAO);
    glBindBuffer(GL_ARRAY_BUFFER, Shadow.QuadBuffer);
    glBufferData(GL_ARRAY_BUFFER, Shadow.Quads.size() * sizeof(float), Shadow.Quads.data(), GL_STREAM_DRAW);
    glActiveTexture(GL_TEXTURE0 + Shadow2DPlanesUnit);

    if (plain)
    {
        const Shadow2DProgram& comp = Shadow.Comp[wideView ? Shadow2DCompWide : Shadow2DComp];
        glUseProgram(comp.Program);
        glUniform1ui(comp.ScaleLoc, Scale);
        glUniform1i(comp.WideOffsetLoc, WingLeft());
        glUniform1i(comp.WideMarginLoc, Margin);
        glUniform1i(comp.WideTopLoc, RowsAbove());
        glUniform1i(comp.WideWeatherLoc, WideWeatherShown);
        glBindTexture(GL_TEXTURE_2D, Shadow.PlanesTex);
        glDrawArrays(GL_TRIANGLES, 0, (GLsizei)(plain / 2));
    }

    if (!Shadow.AffineRuns.empty())
    {
        const Shadow2DProgram& comp = Shadow.Comp[wideView ? Shadow2DAffineWide : Shadow2DAffine];
        glUseProgram(comp.Program);
        glUniform1ui(comp.ScaleLoc, Scale);
        glUniform1i(comp.WideOffsetLoc, WingLeft());
        glUniform1i(comp.WideMarginLoc, Margin);
        glUniform1i(comp.WideTopLoc, RowsAbove());
        glUniform1i(comp.WideWeatherLoc, WideWeatherShown);
        // It reads the BGs' memory and, for runs with changing constants, the blocks, as the planes pass left them bound.
        glActiveTexture(GL_TEXTURE0 + Shadow2DMemUnit);
        glBindTexture(GL_TEXTURE_2D, Shadow.MemTex);
        glActiveTexture(GL_TEXTURE0 + Shadow2DStateUnit);
        glBindTexture(GL_TEXTURE_2D, Shadow.StateTex);
        glActiveTexture(GL_TEXTURE0 + Shadow2DPlanesUnit);
        glBindTexture(GL_TEXTURE_2D, Shadow.StackTex);

        auto signedHalf = [](u32 w) { return (GLint)(s16)(w & 0xFFFF); };
        GLint first = (GLint)(plain / 2);
        for (const AffineRun& run : Shadow.AffineRuns)
        {
            const u32* c = run.Constants;
            glUniform4i(comp.AffineRefLoc, (GLint)c[0], (GLint)c[1], (GLint)c[2], (GLint)c[3]);
            glUniform4i(comp.AffineRot2Loc, signedHalf(c[4]), signedHalf(c[4] >> 16), signedHalf(c[5]), signedHalf(c[5] >> 16));
            glUniform4i(comp.AffineRot3Loc, signedHalf(c[6]), signedHalf(c[6] >> 16), signedHalf(c[7]), signedHalf(c[7] >> 16));
            glUniform4ui(comp.AffineLineLoc, c[8], c[9], c[10], c[11]);
            glUniform1i(comp.AffineRowLoc, run.Row);
            glUniform1i(comp.AffinePerLineLoc, run.PerLine ? 1 : 0);
            glDrawArrays(GL_TRIANGLES, first, 6);
            first += 6;
        }
    }

    glBindTexture(GL_TEXTURE_2D, Shadow.PlanesTex);
    glBindVertexArray(CompVertexArrayID);
    glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    glActiveTexture(GL_TEXTURE1);
}

// Check mode: compares the planes pass's middle 256 columns with what the CPU drew, every 30 frames that draw; synchronous.
void GLCompositor::CheckShadow2D(const GPU& gpu, int backbuf) noexcept
{
    using namespace Shadow2D;

    std::vector<u32> texels(256 * 384 * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, Shadow.PlanesFB);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glReadPixels(WingLeft(), 0, 256, 384, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texels.data());
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);

    u32 mismatches = 0, lines = 0;
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            int row = half * 192 + line;
            // a wings-only line's middle is the CPU's, and its planes come from later memory
            u32 checkFlags = Shadow.State[row * GPU2D::ShadowStateWords + W_Flags];
            if (!(checkFlags & F_Drawn) || (checkFlags & F_WingsOnly))
                continue;
            lines++;
            const u32* planes = &fb[line * (256*3 + 1)];
            for (int x = 0; x < 256; x++)
            {
                for (int plane = 0; plane < 3; plane++)
                {
                    u32 expected = planes[plane * 256 + x];
                    u32 got = texels[(row * 256 + x) * 4 + plane];
                    if (expected == got)
                        continue;
                    if (mismatches++ < 8 && Shadow.Mismatches < 64)
                        Log(LogLevel::Info, "GPU2D mismatch screen=%d line=%d x=%d plane=%d expected=%08X got=%08X unit=%c\n",
                            half, line, x, plane, expected, got,
                            (Shadow.State[row * GPU2D::ShadowStateWords + W_Flags] & F_UnitB) ? 'B' : 'A');
                }
            }
        }
    }
    Shadow.Checks++;
    Shadow.CheckLines += lines;
    Shadow.Mismatches += mismatches;
}

// Debug only: once a second, frames, lines drawn, lines on the CPU by reason, upload and sprite counts, check results.
void GLCompositor::LogShadow2D(const GPU& gpu) noexcept
{
    using namespace Shadow2D;

    s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (Shadow.LogStartNs == 0)
        Shadow.LogStartNs = now;
    Shadow.LogFrames++;
    if (now - Shadow.LogStartNs < 1000000000)
        return;

    Shadow2DRecorder* rec = gpu.Shadow2D.get();
    double perFrame = Shadow.LogFrames ? 1.0 / Shadow.LogFrames : 0.0;
    char reasons[512];
    int length = 0;
    reasons[0] = '\0';
    for (u32 i = R_None + 1; i < R_Count && length < (int)sizeof(reasons) - 32; i++)
    {
        if (Shadow.LogReasons[i])
            length += snprintf(reasons + length, sizeof(reasons) - length, "%s%s:%u", length ? "," : "", ReasonName(i), Shadow.LogReasons[i]);
    }

    Log(LogLevel::Info, "GPU2D mode=%s scale=%d width=%d frames=%u drawn=%u/%u cpu=%s upkb=%.1f inst=%.1f logpages=0 "
        "recus=%.1f checks=%u checklines=%u mismatches=%u failed=%d hires=%llu\n",
        rec->Check ? "check" : rec->Mode == 2 ? "all" : rec->Mode == 3 ? "wide" : "1", Scale, ViewWidth, Shadow.LogFrames,
        Shadow.LogReasons[R_None], Shadow.LogFrames * 384, length ? reasons : "-",
        Shadow.LogUploadBytes * perFrame / 1024.0, Shadow.LogInstances * perFrame,
        rec->RecorderNs * perFrame / 1000.0, Shadow.Checks, Shadow.CheckLines, Shadow.Mismatches, Shadow.Failed ? 1 : 0,
        (unsigned long long)Shadow.LogHiresLines);

    Shadow.LogStartNs = now;
    Shadow.LogFrames = 0;
    Shadow.LogReasons = {};
    Shadow.LogUploadBytes = 0;
    Shadow.LogInstances = 0;
    Shadow.LogHiresLines = 0;
    Shadow.Checks = Shadow.CheckLines = Shadow.Mismatches = 0;
    rec->RecorderNs = 0;
}

// when the recorder is off: the textures and buffers go, the programs stay
void GLCompositor::FreeShadow2DTextures() noexcept
{
    if (!Shadow.MemTex && !Shadow.ObjTex && !Shadow.PlanesTex && !Shadow.InstanceBuffer)
        return;

    glDeleteTextures(1, &Shadow.MemTex);
    glDeleteTextures(1, &Shadow.StateTex);
    glDeleteFramebuffers(1, &Shadow.ObjFB);
    glDeleteRenderbuffers(1, &Shadow.ObjDepth);
    glDeleteTextures(1, &Shadow.ObjTex);
    glDeleteFramebuffers(1, &Shadow.PlanesFB);
    glDeleteTextures(1, &Shadow.PlanesTex);
    glDeleteTextures(1, &Shadow.StackTex);
    glDeleteBuffers(1, &Shadow.InstanceBuffer);
    glDeleteVertexArrays(1, &Shadow.InstanceVAO);
    glDeleteBuffers(1, &Shadow.QuadBuffer);
    glDeleteVertexArrays(1, &Shadow.QuadVAO);
    Shadow.MemTex = Shadow.StateTex = 0;
    Shadow.ObjFB = Shadow.ObjDepth = Shadow.ObjTex = 0;
    Shadow.ObjW = 0;
    Shadow.PlanesFB = Shadow.PlanesTex = Shadow.StackTex = 0;
    Shadow.PlanesW = 0;
    Shadow.InstanceBuffer = Shadow.InstanceVAO = 0;
    Shadow.QuadBuffer = Shadow.QuadVAO = 0;
    Shadow.MemGeneration = 0;
    Shadow.State = std::vector<u32>();
    Shadow.Quads = std::vector<float>();
    Shadow.AffineQuads = std::vector<float>();
    Shadow.AffineRuns = std::vector<AffineRun>();
}

void GLCompositor::FreeShadow2D() noexcept
{
    FreeShadow2DTextures();
    glDeleteProgram(Shadow.ObjProgram);
    for (Shadow2DProgram& comp : Shadow.Comp)
        glDeleteProgram(comp.Program);
    Shadow.ObjProgram = 0;
    Shadow.Comp = {};
}

}
