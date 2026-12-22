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
#include <vector>

#include "GPU.h"
#include "Platform.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

// GPU::Comp1x: the halves whose full draw is a nearest upscale of the 1x draw, because no line on them reads finer than its native pixel
int GLCompositor::PlainHalves(const GPU& gpu, int backbuf, bool wingHold, bool hiresDisplay, bool ctrlCopied) const noexcept
{
    int halves = 0;
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        bool plain = !(wingHold && WingCopy[half]);
        for (int line = 0; plain && line < 192; line++)
        {
            const u32* planes = &fb[line * (256*3 + 1)];
            u32 ctrl = ctrlCopied ? CtrlWords[half * 192 + line] : planes[256*3];
            if (hiresDisplay && (ctrl & HiresDisplayFlag))
                plain = false;
            else if (ViewWidth != 256)
                plain = !(ctrl & ((1u << 22) | (1u << 18) | (3u << 19) | WingHeldBit));
            else if (((ctrl >> 16) & 0x3) == 1)
            {
                for (int x = 0; x < 256; x++)
                {
                    if (((planes[512 + x] >> 24) & 0xF) <= 4)
                    {
                        plain = false;
                        break;
                    }
                }
            }
        }
        if (plain)
            halves |= 1 << half;
    }
    return halves;
}

// Draws half at 1x (or the map's scale when filtered), ViewWidth x 192, from row y, with the main draw's program.
void GLCompositor::DrawHalfAt1x(int half, int y, const SmallHalfDraw& draw) noexcept
{
    glUniform1ui(draw.ScaleLoc, draw.DrawScale);
    if (draw.RowOffsetLoc >= 0)
        glUniform1i(draw.RowOffsetLoc, y - half * 194 * draw.DrawScale);
    glViewport(0, y, ViewWidth * draw.DrawScale, 192 * draw.DrawScale);
    glDrawArrays(GL_TRIANGLES, 12 + half * 6, 6);
}

void GLCompositor::EndHalvesAt1x(const SmallHalfDraw& draw) noexcept
{
    glUniform1ui(draw.ScaleLoc, Scale);
    if (draw.RowOffsetLoc >= 0)
        glUniform1i(draw.RowOffsetLoc, 0);
    glViewport(0, 0, ScreenW, ScreenH);
}

// Comp1x 3: after the full draw, draw halves at 1x into the check target and compare each pixel with its upscale source.
void GLCompositor::CheckComp1x(int backbuf, int halves, const SmallHalfDraw& draw) noexcept
{
    if (OneX.CheckFailed)
        return;
    const int ds = draw.DrawScale;
    if (OneX.CheckW != ViewWidth || OneX.CheckScale != ds)
    {
        FreeComp1xCheck();
        OneX.CheckTex = MakeHiresTexture(GL_RGBA8, ViewWidth * ds, 384 * ds);
        // the draw's 3D frame is on unit 1, which was the active one
        glActiveTexture(GL_TEXTURE1);
        GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
        glGenFramebuffers(1, &OneX.CheckFB);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, OneX.CheckFB);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, OneX.CheckTex, 0);
        glDrawBuffers(1, fbassign);
        if (glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        {
            Log(LogLevel::Error, "COMP1X: the check target is incomplete\n");
            FreeComp1xCheck();
            OneX.CheckFailed = true;
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
            return;
        }
        OneX.CheckW = ViewWidth;
        OneX.CheckScale = ds;
    }

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, OneX.CheckFB);
    for (int half = 0; half < 2; half++)
    {
        if (halves & (1 << half))
            DrawHalfAt1x(half, half * 192 * ds, draw);
    }
    EndHalvesAt1x(draw);

    // each sub-pixel of the full draw upscales the small one's pixel [up] times
    const int smallW = ViewWidth * ds, up = Scale / ds;
    std::vector<u32> small((size_t)smallW * 192 * ds), full((size_t)ScreenW * 192 * Scale);
    std::vector<u8> nativeBad((size_t)ViewWidth * 192);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    for (int half = 0; half < 2; half++)
    {
        if (!(halves & (1 << half)))
            continue;

        glBindFramebuffer(GL_READ_FRAMEBUFFER, OneX.CheckFB);
        glReadPixels(0, half * 192 * ds, smallW, 192 * ds, GL_RGBA, GL_UNSIGNED_BYTE, small.data());
        glBindFramebuffer(GL_READ_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
        glReadPixels(0, half * 194 * Scale, ScreenW, 192 * Scale, GL_RGBA, GL_UNSIGNED_BYTE, full.data());

        std::fill(nativeBad.begin(), nativeBad.end(), 0);
        u32 mismatches = 0, logged = 0;
        for (int y = 0; y < 192 * Scale; y++)
        {
            const u32* row = &full[(size_t)y * ScreenW];
            const u32* smallRow = &small[(size_t)(y / up) * smallW];
            for (int x = 0; x < ScreenW; x++)
            {
                u32 expected = smallRow[x / up];
                if (row[x] == expected)
                    continue;
                mismatches++;
                nativeBad[(y / Scale) * ViewWidth + x / Scale] = 1;
                if (logged < 8 && OneX.Mismatches + mismatches <= 64)
                {
                    logged++;
                    Log(LogLevel::Info, "COMP1X mismatch half=%d x=%d y=%d native=%d,%d full=%08X small=%08X halfscale=%d\n",
                        half, x, y, x / Scale, y / Scale, row[x], expected, ds);
                }
            }
        }
        OneX.Checks++;
        OneX.CheckPixels += (u32)full.size();
        OneX.Mismatches += mismatches;
        for (u8 bad : nativeBad)
            OneX.MismatchNative += bad;
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glViewport(0, 0, ScreenW, ScreenH);
}

// Comp1x stats once a second: frames per half at 1x, why others couldn't (Comp1xOff), and the check mode's mismatches.
void GLCompositor::LogComp1x(const GPU& gpu) noexcept
{
    s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (OneX.LogStartNs == 0)
        OneX.LogStartNs = now;
    OneX.LogFrames++;
    if (now - OneX.LogStartNs < 1000000000)
        return;

    const std::array<u32, Comp1xOff_Count>& off = OneX.LogOff;
    Log(LogLevel::Info, "COMP1X mode=%d scale=%d width=%d frames=%u top=%u bottom=%u both=%u off front=%u scale=%u "
        "view=%u nolines=%u filter=%u shadow=%u checks=%u checkpx=%u mismatches=%u mismatchnative=%u failed=%d "
        "filtered=%u margin=%u\n",
        gpu.Comp1x, Scale, ViewWidth, OneX.LogFrames, OneX.LogHalves[0], OneX.LogHalves[1], OneX.LogHalves[2],
        off[Comp1xOffFront], off[Comp1xOffScale], off[Comp1xOffView], off[Comp1xOffLines], off[Comp1xOffFilter],
        off[Comp1xOffShadow], OneX.Checks, OneX.CheckPixels, OneX.Mismatches, OneX.MismatchNative,
        OneX.CheckFailed ? 1 : 0, OneX.LogFiltered, off[Comp1xOffMargin]);

    OneX.LogStartNs = now;
    OneX.LogFrames = 0;
    OneX.LogHalves = {};
    OneX.LogOff = {};
    OneX.LogFiltered = 0;
    OneX.Checks = OneX.CheckPixels = OneX.Mismatches = OneX.MismatchNative = 0;
}

void GLCompositor::FreeComp1xCheck() noexcept
{
    if (!OneX.CheckTex && !OneX.CheckFB)
        return;
    glDeleteFramebuffers(1, &OneX.CheckFB);
    glDeleteTextures(1, &OneX.CheckTex);
    OneX.CheckFB = OneX.CheckTex = 0;
    OneX.CheckW = OneX.CheckScale = 0;
}

}
