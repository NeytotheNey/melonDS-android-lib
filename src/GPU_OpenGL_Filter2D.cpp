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

#include <algorithm>
#include <chrono>
#include <string>
#include <vector>

#include "GPU.h"
#include "GPU3D_ComputeStats.h"
#include "Platform.h"
#include "GPU_OpenGL_shaders.h"
#include "GPU_OpenGL_HiresCaptureShaders.h"
#include "GPU_OpenGL_Filter2DShaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

// How many MMPX passes this frame gets (0 for none) and everything they need; the map is at the full-scale draw's scale.
int GLCompositor::PrepareFilter2D(const GPU& gpu, bool hasFramebuffers) noexcept
{
    if (gpu.Filter2D == 0 || Scale3D < 2)
    {
        FreeFilter2DTextures();
        return 0;
    }
    if (!hasFramebuffers || Filter2D.Failed || !PrepareFilter2DShaders(ViewWidth != 256))
        return 0;

    // scales above 4 read the 4x map, and scale 3 the 2x one
    int passes = (Scale3D >= 4 && gpu.Filter2D != 2) ? 2 : 1;
    int mapScale = passes == 2 ? 4 : 2;
    if (Filter2D.MapScale != mapScale)
    {
        FreeFilter2DTextures();
        bool made = MakeFilter2DTarget(Filter2D.KeyTex, Filter2D.KeyFB, GL_RG32UI, 256, 384);
        if (made && passes == 2)
            made = MakeFilter2DTarget(Filter2D.Map2xTex, Filter2D.Map2xFB, GL_RG32UI, 512, 768);
        if (made)
            made = MakeFilter2DTarget(Filter2D.MapTex, Filter2D.MapFB, GL_R16UI, 256 * mapScale, 384 * mapScale);
        if (!made)
        {
            Log(LogLevel::Error, "FILTER2D: incomplete framebuffer, staying off\n");
            FreeFilter2DTextures();
            Filter2D.Failed = true;
            return 0;
        }
        Filter2D.MapScale = mapScale;
    }

    return passes;
}

bool GLCompositor::PrepareFilter2DShaders(bool wide) noexcept
{
    if (!Filter2D.KeyShader)
    {
        GLuint shader {};
        if (!OpenGL::CompileVertexFragmentProgram(shader, kHiresCaptureVS, kFilter2DKeyFS,
                "Filter2DKeyShader", {}, {{"oTexel", 0}}))
        {
            Filter2D.Failed = true;
            return false;
        }

        Filter2D.KeyShader = shader;
        Filter2D.KeyHiresCapLoc = glGetUniformLocation(shader, "uHiresCap");
        glUseProgram(shader);
        glUniform1i(glGetUniformLocation(shader, "ScreenTex"), 0);
    }

    if (!Filter2D.MmpxShader)
    {
        GLuint shader {};
        if (!OpenGL::CompileVertexFragmentProgram(shader, kHiresCaptureVS, kFilter2DMmpxFS,
                "Filter2DMmpxShader", {}, {{"oTexel", 0}}))
        {
            Filter2D.Failed = true;
            return false;
        }

        Filter2D.MmpxShader = shader;
        Filter2D.MmpxSrcWLoc = glGetUniformLocation(shader, "uSrcW");
        Filter2D.MmpxScreenHLoc = glGetUniformLocation(shader, "uScreenH");
        Filter2D.MmpxIdentityLoc = glGetUniformLocation(shader, "uIdentity");
        glUseProgram(shader);
        glUniform1i(glGetUniformLocation(shader, "SrcTex"), Filter2DMapUnit);
    }

    Filter2DProgram& comp = Filter2D.Comp[wide];
    if (!comp.Program)
    {
        // which has to come after the #version line, as in PrepareWide
        std::string vs = kCompositorVS;
        std::string fs = CompositorFS();
        if (wide)
            vs.insert(vs.find('\n') + 1, "#define WIDE\n");
        fs.insert(fs.find('\n') + 1, wide ? "#define WIDE\n#define FILTER2D\n" : "#define FILTER2D\n");

        GLuint shader {};
        if (!OpenGL::CompileVertexFragmentProgram(shader, vs, fs,
                wide ? "CompositorShaderWideFilter2D" : "CompositorShaderFilter2D",
                {{"vPosition", 0}, {"vTexcoord", 1}},
                {{"oColor", 0}}))
        {
            Filter2D.Failed = true;
            return false;
        }

        comp.Program = shader;
        comp.ScaleLoc = glGetUniformLocation(shader, "u3DScale");
        comp.RatioLoc = glGetUniformLocation(shader, "uWideRatio");
        comp.OffsetLoc = glGetUniformLocation(shader, "uWideOffset");
        comp.MarginLoc = glGetUniformLocation(shader, "uWideMargin");
        comp.ShiftLoc = glGetUniformLocation(shader, "uWideShiftX");
        comp.TopLoc = glGetUniformLocation(shader, "uWideTop");
        comp.HiresCapLoc = glGetUniformLocation(shader, "uHiresCap");
        comp.MapScaleLoc = glGetUniformLocation(shader, "uFilterMapScale");
        comp.IdentityLoc = glGetUniformLocation(shader, "uFilterIdentity");
        comp.RowOffsetLoc = glGetUniformLocation(shader, "uFilterRowOffset");
        comp.WideWeatherLoc = glGetUniformLocation(shader, "uWideWeather");

        glUseProgram(shader);
        glUniform1i(glGetUniformLocation(shader, "ScreenTex"), 0);
        glUniform1i(glGetUniformLocation(shader, "_3DTex"), 1);
        glUniform1i(glGetUniformLocation(shader, "HeldWingsTex"), 2);
        glUniform1i(glGetUniformLocation(shader, "WingPlanesTex"), WingPlanesUnit);
        glUniform1i(glGetUniformLocation(shader, "HiresBankTex"), HiresBankUnit);
        glUniform1i(glGetUniformLocation(shader, "HiresStreamTex"), HiresStreamUnit);
        glUniform1i(glGetUniformLocation(shader, "FilterMapTex"), Filter2DMapUnit);
        glUniform1i(glGetUniformLocation(shader, "WideWeatherTex"), WideWeatherUnit);
    }

    return true;
}

bool GLCompositor::MakeFilter2DTarget(GLuint& texture, GLuint& fb, GLenum format, int width, int height) noexcept
{
    texture = MakeHiresTexture(format, width, height);
    glGenFramebuffers(1, &fb);

    GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fb);
    glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture, 0);
    glDrawBuffers(1, fbassign);
    return glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
}

// Gives each native pixel its pre-pass key into Filter2D.Keys; returns how many lines changed and marks them.
int GLCompositor::UpdateFilter2DKeys(const GPU& gpu, int backbuf, bool hiresDisplay, bool ctrlCopied) noexcept
{
    constexpr u32 colorMask = 0x3F3F3F;
    constexpr u32 slot3DKey = 1u << 31;
    constexpr u32 stayKey = 1u << 30;

    Filter2D.Keys.resize(256 * 384);
    int changedLines = 0;
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            int outLine = half * 192 + line;
            const u32* planes = &fb[line * (256*3 + 1)];
            u32 ctrl = ctrlCopied ? CtrlWords[outLine] : planes[256*3];
            u32 dispmode = (ctrl >> 16) & 0x3;
            u32* keys = &Filter2D.Keys[outLine * 256];

            u32 diff = 0;
            if (dispmode >= 2 || (hiresDisplay && (ctrl & HiresDisplayFlag)))
            {
                for (int i = 0; i < 256; i++)
                {
                    diff |= keys[i] ^ stayKey;
                    keys[i] = stayKey;
                }
            }
            else if (dispmode == 0)
            {
                // dispmode 0 only reads plane 0
                for (int i = 0; i < 256; i++)
                {
                    u32 key = planes[i] & colorMask;
                    diff |= keys[i] ^ key;
                    keys[i] = key;
                }
            }
            else
            {
                // Plane 1 for the compmodes that show 3D (0-4), plane 0 for the others; both are read so the loop vectorizes.
                for (int i = 0; i < 256; i++)
                {
                    u32 key2D = planes[i] & colorMask;
                    u32 key3D = (planes[256 + i] & colorMask) | slot3DKey;
                    u32 key = ((planes[512 + i] >> 24) & 0xF) <= 4 ? key3D : key2D;
                    diff |= keys[i] ^ key;
                    keys[i] = key;
                }
            }

            Filter2D.LineChanged[outLine] = diff != 0;
            if (diff)
                changedLines++;
        }
    }

    return changedLines;
}

// Rows of a pass's target that can change when source rows [src] did: an MMPX texel at y reads source rows y/2 - 3 to y/2 + 3.
static void WidenFilter2DRuns(const std::vector<GLCompositor::Filter2DRowRun>& src, int screenH,
                              std::vector<GLCompositor::Filter2DRowRun>& dst) noexcept
{
    dst.clear();
    for (const GLCompositor::Filter2DRowRun& run : src)
    {
        int screenFirst = run.First / screenH * screenH;
        int screenLast = run.Last / screenH * screenH + screenH - 1;
        int first = 2 * std::max(run.First - 3, screenFirst);
        int last = 2 * std::min(run.Last + 3, screenLast) + 1;
        if (!dst.empty() && first <= dst.back().Last + 1)
            dst.back().Last = std::max(dst.back().Last, last);
        else
            dst.push_back({first, last});
    }
}

// Fills the filtered 2D map (key pass, MMPX to 2x, 4x at scale 4 and up), or reuses the last map when keys are unchanged.
void GLCompositor::RunFilter2D(const GPU& gpu, int backbuf, bool hiresDisplay, bool ctrlCopied, int passes) noexcept
{
    auto nowNs = []
    {
        return (s64) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };

    s64 checkStart = gpu.Filter2DLogging ? nowNs() : 0;
    int changedLines = UpdateFilter2DKeys(gpu, backbuf, hiresDisplay, ctrlCopied);
    bool identity = gpu.Filter2D == 3;
    // the targets hold what these passes made from the last keys
    bool mapValid = Filter2D.MapPasses == passes && Filter2D.MapIdentity == identity;
    bool reuse = changedLines == 0 && mapValid;
    // Filter2DRows: redraw only the rows the changed lines reach, unless the targets don't hold this mode's map.
    bool full = !mapValid || gpu.Filter2DRows == 0;

    // Rows each pass draws: the changed lines for the key pass, widened by each MMPX pass.
    std::array<std::vector<Filter2DRowRun>, 3>& runs = Filter2D.Runs;
    if (!reuse)
    {
        for (std::vector<Filter2DRowRun>& passRuns : runs)
            passRuns.clear();
        if (full)
        {
            runs[0].push_back({0, 383});
            runs[1].push_back({0, 767});
            if (passes == 2)
                runs[2].push_back({0, 1535});
        }
        else
        {
            for (int line = 0; line < 384; line++)
            {
                if (!Filter2D.LineChanged[line])
                    continue;
                if (!runs[0].empty() && runs[0].back().Last == line - 1)
                    runs[0].back().Last = line;
                else
                    runs[0].push_back({line, line});
            }
            WidenFilter2DRuns(runs[0], 192, runs[1]);
            if (passes == 2)
                WidenFilter2DRuns(runs[1], 384, runs[2]);
        }
    }

    if (gpu.Filter2DLogging)
    {
        s64 checkNs = nowNs() - checkStart;
        Filter2D.LogCheckNs += checkNs;
        Filter2D.LogCheckMaxNs = std::max(Filter2D.LogCheckMaxNs, checkNs);
        Filter2D.LogChangedLines += changedLines;
        if (reuse)
        {
            Filter2D.LogSkipped++;
        }
        else
        {
            Filter2D.LogRan++;
            if (!full)
                Filter2D.LogPartial++;
            for (int pass = 0; pass < 3; pass++)
            {
                for (const Filter2DRowRun& run : runs[pass])
                    Filter2D.LogRows[pass] += run.Last - run.First + 1;
            }
        }
    }

    if (reuse)
    {
        // the unit may have been used since
        glActiveTexture(GL_TEXTURE0 + Filter2DMapUnit);
        glBindTexture(GL_TEXTURE_2D, Filter2D.MapTex);
        glActiveTexture(GL_TEXTURE0);
        return;
    }

    BeginGPUTimer(ComputePass::CompFilter);

    // kHiresCaptureVS needs no attributes, but the VAO may be the 3D renderer's
    glBindVertexArray(CompVertexArrayID);

    DrawFilter2DPasses(hiresDisplay, identity, passes, full);
    if (!full && gpu.Filter2DRows == 2 && (Filter2D.RowCheckRuns++ % 30) == 0)
        CheckFilter2DRows(hiresDisplay, identity, passes);

    glBindTexture(GL_TEXTURE_2D, Filter2D.MapTex);
    glActiveTexture(GL_TEXTURE0);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glViewport(0, 0, ScreenW, ScreenH);

    Filter2D.MapPasses = passes;
    Filter2D.MapIdentity = identity;
}

// RunFilter2D's passes over Filter2D.Runs; a full redraw tells tiled GPUs old contents don't matter, a partial one scissors.
void GLCompositor::DrawFilter2DPasses(bool hiresDisplay, bool identity, int passes, bool full) noexcept
{
    const GLenum attachment = GL_COLOR_ATTACHMENT0;
    GLboolean scissor = GL_FALSE;
    GLint box[4] {};
    if (!full)
    {
        scissor = glIsEnabled(GL_SCISSOR_TEST);
        glGetIntegerv(GL_SCISSOR_BOX, box);
        if (!scissor)
            glEnable(GL_SCISSOR_TEST);
    }
    auto draw = [&](int pass, int width)
    {
        if (full)
        {
            glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &attachment);
            glDrawArrays(GL_TRIANGLES, 0, 3);
            return;
        }
        for (const Filter2DRowRun& run : Filter2D.Runs[pass])
        {
            glScissor(0, run.First, width, run.Last - run.First + 1);
            glDrawArrays(GL_TRIANGLES, 0, 3);
        }
    };

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Filter2D.KeyFB);
    glViewport(0, 0, 256, 384);
    glUseProgram(Filter2D.KeyShader);
    glUniform1i(Filter2D.KeyHiresCapLoc, hiresDisplay);
    draw(0, 256);

    glUseProgram(Filter2D.MmpxShader);
    glUniform1i(Filter2D.MmpxIdentityLoc, identity);
    glActiveTexture(GL_TEXTURE0 + Filter2DMapUnit);

    glBindTexture(GL_TEXTURE_2D, Filter2D.KeyTex);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, passes == 2 ? Filter2D.Map2xFB : Filter2D.MapFB);
    glViewport(0, 0, 512, 768);
    glUniform1i(Filter2D.MmpxSrcWLoc, 256);
    glUniform1i(Filter2D.MmpxScreenHLoc, 192);
    draw(1, 512);

    if (passes == 2)
    {
        glBindTexture(GL_TEXTURE_2D, Filter2D.Map2xTex);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, Filter2D.MapFB);
        glViewport(0, 0, 1024, 1536);
        glUniform1i(Filter2D.MmpxSrcWLoc, 512);
        glUniform1i(Filter2D.MmpxScreenHLoc, 384);
        draw(2, 1024);
    }

    if (!full)
    {
        glScissor(box[0], box[1], box[2], box[3]);
        if (!scissor)
            glDisable(GL_SCISSOR_TEST);
    }
}

// Filter2DRows 2: after a partial redraw, redraw all in full and count differing texels; the frame shows the full draw.
void GLCompositor::CheckFilter2DRows(bool hiresDisplay, bool identity, int passes) noexcept
{
    struct Target { GLuint FB; int W, H; };
    std::array<Target, 3> targets {{
        {Filter2D.KeyFB, 256, 384},
        {passes == 2 ? Filter2D.Map2xFB : Filter2D.MapFB, 512, 768},
        {Filter2D.MapFB, 1024, 1536},
    }};
    auto read = [&](std::array<std::vector<u32>, 3>& out)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
        for (int pass = 0; pass < (passes == 2 ? 3 : 2); pass++)
        {
            const Target& t = targets[pass];
            out[pass].resize((size_t)t.W * t.H * 4);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, t.FB);
            glReadPixels(0, 0, t.W, t.H, GL_RGBA_INTEGER, GL_UNSIGNED_INT, out[pass].data());
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    };

    std::array<std::vector<u32>, 3> partial, full;
    read(partial);
    DrawFilter2DPasses(hiresDisplay, identity, passes, true);
    read(full);

    u32 mismatches = 0, logged = 0;
    for (int pass = 0; pass < (passes == 2 ? 3 : 2); pass++)
    {
        const Target& t = targets[pass];
        for (int y = 0; y < t.H; y++)
        {
            for (int x = 0; x < t.W; x++)
            {
                size_t i = ((size_t)y * t.W + x) * 4;
                if (partial[pass][i] == full[pass][i] && partial[pass][i + 1] == full[pass][i + 1])
                    continue;
                mismatches++;
                if (logged < 8 && Filter2D.LogRowMismatches + mismatches <= 64)
                {
                    logged++;
                    Log(LogLevel::Info, "FILTER2D rowcheck mismatch pass=%d x=%d y=%d partial=%08X,%08X full=%08X,%08X\n",
                        pass, x, y, partial[pass][i], partial[pass][i + 1], full[pass][i], full[pass][i + 1]);
                }
            }
        }
    }
    Filter2D.LogRowChecks++;
    Filter2D.LogRowMismatches += mismatches;
}

void GLCompositor::FreeFilter2DTextures() noexcept
{
    if (!Filter2D.KeyTex)
        return;

    glDeleteFramebuffers(1, &Filter2D.KeyFB);
    glDeleteFramebuffers(1, &Filter2D.Map2xFB);
    glDeleteFramebuffers(1, &Filter2D.MapFB);
    glDeleteTextures(1, &Filter2D.KeyTex);
    glDeleteTextures(1, &Filter2D.Map2xTex);
    glDeleteTextures(1, &Filter2D.MapTex);
    Filter2D.KeyTex = Filter2D.KeyFB = 0;
    Filter2D.Map2xTex = Filter2D.Map2xFB = 0;
    Filter2D.MapTex = Filter2D.MapFB = 0;
    Filter2D.MapScale = 0;
    Filter2D.MapPasses = 0;
    Filter2D.Keys = std::vector<u32>();
}

void GLCompositor::FreeFilter2D() noexcept
{
    FreeFilter2DTextures();
    glDeleteProgram(Filter2D.KeyShader);
    glDeleteProgram(Filter2D.MmpxShader);
    for (Filter2DProgram& comp : Filter2D.Comp)
        glDeleteProgram(comp.Program);
    for (std::array<Down3DProgram, 4>& view : Filter2D.Down3D)
    {
        for (Down3DProgram& program : view)
            glDeleteProgram(program.Program);
    }
    Filter2D.KeyShader = 0;
    Filter2D.MmpxShader = 0;
    Filter2D.Comp = {};
    Filter2D.Down3D = {};
}

// Debug only: once a second, the filtered 2D mode, scale, passes, frames that ran or reused the map, and row stats.
void GLCompositor::LogFilter2D(const GPU& gpu, int passes) noexcept
{
    s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (Filter2D.LogStartNs == 0)
        Filter2D.LogStartNs = now;
    Filter2D.LogFrames++;
    if (now - Filter2D.LogStartNs < 1000000000)
        return;

    u32 checked = Filter2D.LogRan + Filter2D.LogSkipped;
    double perChecked = checked ? 1.0 / checked : 0.0;
    double perRan = Filter2D.LogRan ? 1.0 / Filter2D.LogRan : 0.0;
    Log(LogLevel::Info, "FILTER2D mode=%d scale=%d passes=%d mapscale=%d frames=%u ran=%u skipped=%u "
        "changedlines=%.1f checkus=%.1f checkmaxus=%.1f failed=%d rows=%d partial=%u passrows=%.1f/%.1f/%.1f "
        "rowchecks=%u rowmismatches=%u\n",
        gpu.Filter2D, Scale, passes, Filter2D.MapScale, Filter2D.LogFrames, Filter2D.LogRan, Filter2D.LogSkipped,
        Filter2D.LogChangedLines * perChecked, Filter2D.LogCheckNs * perChecked / 1000.0,
        Filter2D.LogCheckMaxNs / 1000.0, Filter2D.Failed ? 1 : 0, gpu.Filter2DRows, Filter2D.LogPartial,
        Filter2D.LogRows[0] * perRan, Filter2D.LogRows[1] * perRan, Filter2D.LogRows[2] * perRan,
        Filter2D.LogRowChecks, Filter2D.LogRowMismatches);

    Filter2D.LogStartNs = now;
    Filter2D.LogFrames = 0;
    Filter2D.LogRan = Filter2D.LogSkipped = Filter2D.LogChangedLines = 0;
    Filter2D.LogCheckNs = Filter2D.LogCheckMaxNs = 0;
    Filter2D.LogPartial = 0;
    Filter2D.LogRows = {};
    Filter2D.LogRowChecks = Filter2D.LogRowMismatches = 0;
}

}
