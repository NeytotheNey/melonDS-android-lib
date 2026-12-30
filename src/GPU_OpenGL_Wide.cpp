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
#include <string>

#include "GPU.h"
#include "Platform.h"
#include "GPU_OpenGL_shaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

bool GLCompositor::PrepareWide() noexcept
{
    if (CompShaderWide || CompShaderWideFailed)
        return CompShaderWide != 0;

    // the same shaders with WIDE defined, which has to come after the #version line
    std::string vs = kCompositorVS;
    std::string fs = CompositorFS();
    vs.insert(vs.find('\n') + 1, "#define WIDE\n");
    fs.insert(fs.find('\n') + 1, "#define WIDE\n");

    GLuint shader {};
    if (!OpenGL::CompileVertexFragmentProgram(shader,
            vs, fs,
            "CompositorShaderWide",
            {{"vPosition", 0}, {"vTexcoord", 1}},
            {{"oColor", 0}}))
    {
        CompShaderWideFailed = true;
        return false;
    }

    CompShaderWide = shader;
    CompWideScaleLoc = glGetUniformLocation(CompShaderWide, "u3DScale");
    CompWideRatioLoc = glGetUniformLocation(CompShaderWide, "uWideRatio");
    CompWideOffsetLoc = glGetUniformLocation(CompShaderWide, "uWideOffset");
    CompWideHiresCapLoc = glGetUniformLocation(CompShaderWide, "uHiresCap");
    CompWideMarginLoc = glGetUniformLocation(CompShaderWide, "uWideMargin");
    CompWideShiftLoc = glGetUniformLocation(CompShaderWide, "uWideShiftX");
    CompWideTopLoc = glGetUniformLocation(CompShaderWide, "uWideTop");
    CompWideWeatherLoc = glGetUniformLocation(CompShaderWide, "uWideWeather");

    glUseProgram(CompShaderWide);
    glUniform1i(glGetUniformLocation(CompShaderWide, "ScreenTex"), 0);
    glUniform1i(glGetUniformLocation(CompShaderWide, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(CompShaderWide, "HeldWingsTex"), 2);
    glUniform1i(glGetUniformLocation(CompShaderWide, "WingPlanesTex"), WingPlanesUnit);
    glUniform1i(glGetUniformLocation(CompShaderWide, "HiresBankTex"), HiresBankUnit);
    glUniform1i(glGetUniformLocation(CompShaderWide, "HiresStreamTex"), HiresStreamUnit);
    glUniform1i(glGetUniformLocation(CompShaderWide, "WideWeatherTex"), WideWeatherUnit);

    glGenTextures(1, &WingPlanesTex);
    glActiveTexture(GL_TEXTURE0 + WingPlanesUnit);
    glBindTexture(GL_TEXTURE_2D, WingPlanesTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8UI, GPU2D::WingPlanesWords, 192*2, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, NULL);
    glActiveTexture(GL_TEXTURE0);

    return true;
}

// A new HeldWingsTex [width] pixels wide and as tall as the output, bound to the active unit and as the draw framebuffer.
void GLCompositor::CreateHeldWings(int width) noexcept
{
    glGenTextures(1, &HeldWingsTex);
    glBindTexture(GL_TEXTURE_2D, HeldWingsTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, width, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

    glGenFramebuffers(1, &HeldWingsFB);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, HeldWingsFB);
    glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, HeldWingsTex, 0);

    HeldWingsW = width;
    HeldWingsH = ScreenH;
}

int GLCompositor::PrepareWingHold(const GPU& gpu, int backbuf) noexcept
{
    int topWingLines = 0;
    std::array<bool, 2> live {};
    std::array<std::array<u32, 6>, 2> liveLines {}, blackLines {};
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            u32 ctrl = fb[line * (256*3 + 1) + 256*3];
            if (ctrl & (1 << 22))
                live[half] = true;

            if (ctrl & (1 << 18))
            {
                liveLines[half][line >> 5] |= 1u << (line & 31);
                topWingLines += half == 0;
            }
            else if (!(ctrl & (1 << 21)))
                blackLines[half][line >> 5] |= 1u << (line & 31);
        }

        WingHoldHalf& hold = WingHold[half];
        hold.SinceLive = live[half] ? 0 : std::min(hold.SinceLive + 1, WingHoldNever);
        hold.SinceCopy = std::min(hold.SinceCopy + 1, WingHoldNever);
    }

    // a half's live wings are copied while unit A was in the other half in the last 2 frames
    WingCopy[0] = live[0] && WingHold[1].SinceLive <= 2;
    WingCopy[1] = live[1] && WingHold[0].SinceLive <= 2;

    // with a margin, the output's size, as the margin rows are kept full width (CopyHeldWings)
    int heldW = CurrentHeldLayout().Width() * Scale;
    if ((WingCopy[0] || WingCopy[1]) && (HeldWingsW != heldW || HeldWingsH != ScreenH))
    {
        glDeleteFramebuffers(1, &HeldWingsFB);
        glDeleteTextures(1, &HeldWingsTex);
        glActiveTexture(GL_TEXTURE2);
        CreateHeldWings(heldW);
        // what was in the old texture is gone
        WingHold[0].SinceCopy = WingHold[1].SinceCopy = WingHoldNever;
    }

    WingHoldLines = {};
    for (int half = 0; half < 2; half++)
    {
        WingHoldHalf& hold = WingHold[half];
        if (live[half])
        {
            hold.HoldRun = 0;
            continue;
        }

        if (WingHold[half ^ 1].SinceLive != 0 || hold.SinceCopy > 2 || hold.HoldRun >= 2)
            continue;

        hold.HoldRun++;
        for (int i = 0; i < 6; i++)
            WingHoldLines[half * 6 + i] = hold.CopyLines[i] & blackLines[half][i];
    }

    // The shader reads the held flag from the control words, so UploadFrameInputs uploads this copy over them; the bit is cleared elsewhere.
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            int outLine = half * 192 + line;
            u32 ctrl = fb[line * (256*3 + 1) + 256*3] & ~WingHeldBit;
            if ((WingHoldLines[outLine >> 5] >> (outLine & 31)) & 1)
                ctrl |= WingHeldBit;
            CtrlWords[outLine] = ctrl;
        }
    }

    for (int half = 0; half < 2; half++)
    {
        if (WingCopy[half])
            WingHold[half].CopyLines = liveLines[half];
    }
    // Held lines show 3D wings too (only black lines are held, so no double count), keeping a dual-screen 3D game's top screen counted.
    for (int i = 0; i < 6; i++)
        topWingLines += __builtin_popcount(WingHoldLines[i]);
    return topWingLines;
}

// The held wings for the view just set, from the texture as [from] had it: what both views have, black around it.
void GLCompositor::MoveHeldWings(const HeldWingsLayout& from) noexcept
{
    const HeldWingsLayout to = CurrentHeldLayout();
    GLint lastTexture = 0;
    glGetIntegerv(GL_TEXTURE_BINDING_2D, &lastTexture);
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (scissor)
        glDisable(GL_SCISSOR_TEST);

    const GLuint oldTex = HeldWingsTex, oldFB = HeldWingsFB;
    CreateHeldWings(to.Width() * Scale);
    const GLfloat black[4] = {0, 0, 0, 0};
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glClearBufferfv(GL_COLOR, 0, black);

    glBindFramebuffer(GL_READ_FRAMEBUFFER, oldFB);
    auto copy = [this](int fromX, int fromY, int toX, int toY, int width, int height)
    {
        if (width > 0 && height > 0)
            glBlitFramebuffer(fromX * Scale, fromY * Scale, (fromX + width) * Scale, (fromY + height) * Scale,
                              toX * Scale, toY * Scale, (toX + width) * Scale, (toY + height) * Scale, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    };
    const int left = std::min(from.Left, to.Left), right = std::min(from.Right, to.Right);
    for (int half = 0; half < 2; half++)
    {
        copy(from.Left - left, from.LineRow(half), to.Left - left, to.LineRow(half), left, 192);
        copy(from.RightX(), from.LineRow(half), to.RightX(), to.LineRow(half), right, 192);
    }
    if (from.Margin && to.Margin)
    {
        const int above = std::min(from.Above, to.Above), width = left + 256 + right;
        copy(from.Left - left, from.Above - above, to.Left - left, to.Above - above, width, above);
        copy(from.Left - left, from.Above + 192, to.Left - left, to.Above + 192, width, std::min(from.Below(), to.Below()));
    }

    glDeleteFramebuffers(1, &oldFB);
    glDeleteTextures(1, &oldTex);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindTexture(GL_TEXTURE_2D, (GLuint)lastTexture == oldTex ? HeldWingsTex : (GLuint)lastTexture);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
}

// Copies the wings of the halves PrepareWingHold picked from the output just drawn (first WingLeft() and last WingRight() columns).
void GLCompositor::CopyHeldWings(int backbuf) noexcept
{
    int leftW = WingLeft() * Scale, rightW = WingRight() * Scale;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, HeldWingsFB);

    for (int half = 0; half < 2; half++)
    {
        if (!WingCopy[half])
            continue;

        int y0 = HalfLineRow(half) * Scale;
        int y1 = y0 + 192 * Scale;
        int rightX = Margin ? ScreenW - rightW : leftW;
        glBlitFramebuffer(0, y0, leftW, y1, 0, y0, leftW, y1, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBlitFramebuffer(ScreenW - rightW, y0, ScreenW, y1, rightX, y0, rightX + rightW, y1,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        if (half == 0 && Margin)
        {
            int top = RowsAbove() * Scale, bottom = (192 + RowsAbove()) * Scale, end = TopRows() * Scale;
            glBlitFramebuffer(0, 0, ScreenW, top, 0, 0, ScreenW, top, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBlitFramebuffer(0, bottom, ScreenW, end, 0, bottom, ScreenW, end,
                              GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        WingHold[half].SinceCopy = 0;
    }

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
}

// The frame's weather layer, from the top screen's buffer where unit A stayed all frame (WideWeatherFrame set at the Blit).
bool GLCompositor::PrepareWideWeather(const GPU& gpu, int backbuf) noexcept
{
    if (!In->WideWeatherFrame)
        return false;

    glActiveTexture(GL_TEXTURE0 + WideWeatherUnit);
    if (!WideWeatherTex)
    {
        glGenTextures(1, &WideWeatherTex);
        glBindTexture(GL_TEXTURE_2D, WideWeatherTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8UI, 256, 192, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, NULL);
    }
    else
        glBindTexture(GL_TEXTURE_2D, WideWeatherTex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 192, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE,
                    &gpu.Framebuffer[backbuf][0][GPU2D::AccelWeatherStart]);
    glActiveTexture(GL_TEXTURE0);
    return true;
}

// GPU::WideField 4: checks the field edge carry after the middle and wings are drawn and before the held wings are copied
void GLCompositor::RunWideFieldCheck(int backbuf) noexcept
{
    WideFieldState& wf = WideField;
    wf.Rows = {};
    u32 left = 0, right = 0;
    for (int row = 0; row < 384; row++)
    {
        u32 ctrl = CtrlWords[row];
        if (ctrl & (1u << 19))
        {
            wf.Rows[row >> 5] |= 1u << (row & 31);
            left++;
        }
        if (ctrl & (1u << 20))
        {
            wf.Rows[12 + (row >> 5)] |= 1u << (row & 31);
            right++;
        }
    }
    if (left || right)
        CheckWideField(backbuf);
    LogWideField(left, right);
}

// GPU::WideField 4: a WIDEFIELD line every 60 frames with the carried frames and rows, and the check's totals
void GLCompositor::LogWideField(u32 left, u32 right) noexcept
{
    WideFieldState& wf = WideField;
    wf.Frames++;
    wf.LeftRows += left;
    wf.RightRows += right;
    if (left || right)
        wf.CarriedFrames++;
    if (wf.Frames < 60)
        return;
    Log(LogLevel::Info, "WIDEFIELD frames=%u carried=%u leftrows=%u rightrows=%u checks=%u mismatches=%u\n",
        wf.Frames, wf.CarriedFrames, wf.LeftRows, wf.RightRows, wf.Checks, wf.Mismatches);
    wf.Frames = wf.CarriedFrames = wf.LeftRows = wf.RightRows = wf.Checks = wf.Mismatches = 0;
}

// GPU::WideField 4: reads the output back and compares each flagged row's wing pixels with the edge pixel the carry should have put there
void GLCompositor::CheckWideField(int backbuf) noexcept
{
    WideFieldState& wf = WideField;
    wf.Readback.resize((size_t)ScreenW * ScreenH * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    glReadPixels(0, 0, ScreenW, ScreenH, GL_RGBA, GL_UNSIGNED_BYTE, wf.Readback.data());
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);

    const u32* pixels = (const u32*)wf.Readback.data();
    const int wingLeft = WingLeft(), x0 = wingLeft * Scale, x1 = x0 + 256 * Scale;
    u32 mismatches = 0, pixelsChecked = 0;
    for (int row = 0; row < 384; row++)
    {
        int native = row < 192 ? RowsAbove() + row : HalfLineRow(1) + row - 192;
        for (int side = 0; side < 2; side++)
        {
            if (!((wf.Rows[side * 12 + (row >> 5)] >> (row & 31)) & 1))
                continue;
            for (int sub = 0; sub < Scale; sub++)
            {
                const u32* line = &pixels[(size_t)(native * Scale + sub) * ScreenW];
                for (int x = side ? x1 : 0; x < (side ? ScreenW : x0); x++)
                {
                    int nx = x / Scale - wingLeft;
                    int column = side ? 254 + (nx & 1) : (nx & 1);
                    u32 expected = line[(wingLeft + column) * Scale + x % Scale];
                    pixelsChecked++;
                    if (line[x] == expected)
                        continue;
                    if (mismatches++ < 4)
                        Log(LogLevel::Info, "WIDEFIELD mismatch row=%d side=%d sub=%d x=%d got=%08X expected=%08X\n",
                            row, side, sub, x, line[x], expected);
                }
            }
        }
    }
    wf.Checks++;
    wf.Mismatches += mismatches;
    Log(LogLevel::Info, "WIDEFIELD check pixels=%u mismatches=%u\n", pixelsChecked, mismatches);
}

}
