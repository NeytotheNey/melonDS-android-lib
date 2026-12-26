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
#include <atomic>
#include <chrono>
#include <string.h>
#include <vector>

#include "GPU.h"
#include "GPU_Shadow2D.h"
#include "Platform.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

// GPU::Comp1x: whether the half's full draw is a nearest upscale of its 1x draw, because no line on it reads finer than its native pixel
bool GLCompositor::IsPlainHalf(const GPU& gpu, int backbuf, int half, bool wingHold, bool hiresDisplay, bool ctrlCopied) const noexcept
{
    if (wingHold && WingCopy[half])
        return false;
    const u32* fb = gpu.Framebuffer[backbuf][half].get();
    for (int line = 0; line < 192; line++)
    {
        const u32* planes = &fb[line * (256*3 + 1)];
        u32 ctrl = ctrlCopied ? CtrlWords[half * 192 + line] : planes[256*3];
        if (hiresDisplay && (ctrl & HiresDisplayFlag))
            return false;
        if (ViewWidth != 256)
        {
            if (ctrl & ((1u << 22) | (1u << 18) | (3u << 19) | WingHeldBit))
                return false;
        }
        else if (((ctrl >> 16) & 0x3) == 1)
        {
            for (int x = 0; x < 256; x++)
            {
                if (((planes[512 + x] >> 24) & 0xF) <= 4)
                    return false;
            }
        }
    }
    return true;
}

int GLCompositor::PlainHalves(const GPU& gpu, int backbuf, bool wingHold, bool hiresDisplay, bool ctrlCopied) const noexcept
{
    int halves = 0;
    for (int half = 0; half < 2; half++)
    {
        if (IsPlainHalf(gpu, backbuf, half, wingHold, hiresDisplay, ctrlCopied))
            halves |= 1 << half;
    }
    return halves;
}

// GPU::SkipScreen: the id of the half's picture, the last one's if nothing the draw reads changed, or 0 if the half isn't plain.
u64 GLCompositor::PictureId(const GPU& gpu, int backbuf, int half, const PictureSettings& settings, bool wingHold, bool hiresDisplay,
                            bool ctrlCopied) noexcept
{
    constexpr size_t LineWords = 256*3 + 1;
    // from one counter, so a new game's compositor never gives an id again
    static std::atomic<u64> lastId = 0;

    HalfPicture& last = Pictures.Halves[half];
    const u32* fb = gpu.Framebuffer[backbuf][half].get();
    auto ctrlWord = [&](int line) { return ctrlCopied ? CtrlWords[half * 192 + line] : fb[line * LineWords + 256*3]; };

    int line = 0;
    if (last.Id != 0 && last.Settings == settings)
    {
        for (; line < 192; line++)
        {
            const u32* planes = &fb[line * LineWords];
            const u32* lastPlanes = &last.Lines[line * LineWords];
            u32 ctrl = ctrlWord(line);
            // planes 1 and 2 are only written and read on regular display lines; a plain half's wings read the control word alone
            size_t words = ((ctrl >> 16) & 0x3) == 1 ? 256*3 : 256;
            if (ctrl != lastPlanes[256*3] || memcmp(planes, lastPlanes, words * sizeof(u32)) != 0)
                break;
        }
        if (line == 192)
        {
            last.ChangedRun = 0;
            Pictures.LogSame[half]++;
            return last.Id;
        }
    }

    // a half that changes on every frame is copied on every 8th only, as the copy costs more than the compare
    if (++last.ChangedRun > 8 && (last.ChangedRun % 8) != 0)
        return 0;
    if (!IsPlainHalf(gpu, backbuf, half, wingHold, hiresDisplay, ctrlCopied))
        return 0;

    // the lines before this one are the same
    last.Lines.resize(192 * LineWords);
    for (; line < 192; line++)
    {
        u32* lastPlanes = &last.Lines[line * LineWords];
        memcpy(lastPlanes, &fb[line * LineWords], 256*3 * sizeof(u32));
        lastPlanes[256*3] = ctrlWord(line);
    }
    last.Settings = settings;
    last.Id = ++lastId;
    return last.Id;
}

// GPU::SkipScreen: the ids of the [halves] this frame draws into the frontend's texture, for TakeOutputLayout
void GLCompositor::PickPictureIds(const GPU& gpu, int backbuf, bool wingHold, bool hiresDisplay, bool ctrlCopied, int filterPasses,
                                  int capMode, int shadowLines, int halves, int halvesAt1x, int smallScale) noexcept
{
    auto nowNs = []
    {
        return (s64) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    const bool logging = gpu.SceneStats || gpu.GLTimers;
    s64 startNs = logging ? nowNs() : 0;

    for (int half = 0; half < 2; half++)
    {
        if (!(halves & (1 << half)))
            continue;
        // the GPU 2D shadow draws over its lines from live 2D memory
        bool shadowed = false;
        for (int line = 0; shadowLines > 0 && !shadowed && line < 192; line++)
            shadowed = Shadow.State[(half * 192 + line) * GPU2D::ShadowStateWords + Shadow2D::W_Flags] & Shadow2D::F_Drawn;
        if (shadowed)
            continue;

        const PictureSettings settings {Scale, Scale3D, ViewWidth, Margin, ShiftX, ShiftY, hiresDisplay, capMode, filterPasses,
            gpu.Filter2D, Filter2D.MapScale, (halvesAt1x >> half) & 1, smallScale};
        OneX.PictureIds[backbuf][half] = PictureId(gpu, backbuf, half, settings, wingHold, hiresDisplay, ctrlCopied);
    }

    if (logging)
        LogPictures(startNs, nowNs());
}

// Debug only, once a second: frames, the ones whose half kept its picture id, and the CPU time of the compare and copy.
void GLCompositor::LogPictures(s64 startNs, s64 endNs) noexcept
{
    s64 ns = endNs - startNs;
    Pictures.LogFrames++;
    Pictures.LogNs += ns;
    Pictures.LogMaxNs = std::max(Pictures.LogMaxNs, ns);
    if (Pictures.LogStartNs == 0)
        Pictures.LogStartNs = startNs;
    if (endNs - Pictures.LogStartNs < 1000000000)
        return;

    Log(LogLevel::Info, "SKIPSCREEN frames=%u sametop=%u samebottom=%u cpu_us=%.1f cpu_max_us=%.1f\n", Pictures.LogFrames,
        Pictures.LogSame[0], Pictures.LogSame[1], Pictures.LogNs / 1e3 / Pictures.LogFrames, Pictures.LogMaxNs / 1e3);
    Pictures.LogStartNs = endNs;
    Pictures.LogFrames = 0;
    Pictures.LogSame = {};
    Pictures.LogNs = Pictures.LogMaxNs = 0;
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
