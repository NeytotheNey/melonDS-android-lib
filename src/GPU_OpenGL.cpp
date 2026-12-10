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
#include <assert.h>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "NDS.h"
#include "GPU.h"
#include "GPU3D_OpenGL.h"
#include "GPU3D_ComputeStats.h"
#include "GPU_CaptureReads.h"
#include "GPU_HiresStream.h"
#include "GPU_Shadow2D.h"
#include "OpenGLSupport.h"
#include "Platform.h"
#include "GPU_OpenGL_shaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

std::string GLCompositor::CompositorFS()
{
    return std::string(kCompositorFS_Nearest_Head) + kCompositePixelFS + kCompositorFS_Nearest_Main + kCompositorFS_Nearest_Entry;
}

// The OutputCap program with the DOWN3D entry point in OutputCap3D mode, for the 256 or wide view, filtered or not.
std::string GLCompositor::Down3DFS(int mode, bool wide, bool filter)
{
    std::string fs = std::string(kCompositorFS_Nearest_Head) + kCompositePixelFS + kCompositorFS_Nearest_Main
                   + kDown3DTapsFS + kCompositorFS_Down3D_Entry;
    // after the #version line, as in PrepareWide
    fs.insert(fs.find('\n') + 1, std::string(wide ? "#define WIDE\n" : "") + (filter ? "#define FILTER2D\n" : "")
              + "#define DOWN3D\n#define DOWN3D_MODE " + std::to_string(mode) + "\n");
    return fs;
}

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

std::string GLCompositor::HiresCaptureFS()
{
    return std::string(kHiresCaptureFS_Head) + kCompositePixelFS + kHiresCaptureFS_Main;
}

// The OutputCap capture program with DOWN3D defined, in OutputCap3D mode [mode].
std::string GLCompositor::HiresCaptureDown3DFS(int mode)
{
    std::string fs = std::string(kHiresCaptureFS_Head) + kCompositePixelFS + kDown3DTapsFS + kHiresCaptureFS_Main;
    // after the #version line, as in PrepareWide
    fs.insert(fs.find('\n') + 1, "#define DOWN3D\n#define DOWN3D_MODE " + std::to_string(mode) + "\n");
    return fs;
}

std::optional<GLCompositor> GLCompositor::New() noexcept
{
    assert(glBindAttribLocation != nullptr);
    GLuint CompShader {};

    if (!OpenGL::CompileVertexFragmentProgram(CompShader,
            kCompositorVS, CompositorFS(),
            "CompositorShader",
            {{"vPosition", 0}, {"vTexcoord", 1}},
            {{"oColor", 0}}))
        return std::nullopt;

    return { GLCompositor(CompShader) };
}

// CompShader's uniform locations and texture units, which leaves it bound
void GLCompositor::SetupCompShader() noexcept
{
    CompScaleLoc = glGetUniformLocation(CompShader, "u3DScale");
    CompHiresCapLoc = glGetUniformLocation(CompShader, "uHiresCap");

    glUseProgram(CompShader);
    GLuint screenTextureUniform = glGetUniformLocation(CompShader, "ScreenTex");
    glUniform1i(screenTextureUniform, 0);
    GLuint _3dTextureUniform = glGetUniformLocation(CompShader, "_3DTex");
    glUniform1i(_3dTextureUniform, 1);
    glUniform1i(glGetUniformLocation(CompShader, "HiresBankTex"), HiresBankUnit);
    glUniform1i(glGetUniformLocation(CompShader, "HiresStreamTex"), HiresStreamUnit);
}

// CompShader again with highp floats above scale 8; a failed build keeps the old program and isn't retried until the scale crosses 8.
void GLCompositor::BuildCompShader(bool highScale) noexcept
{
    CompShaderForHighScale = highScale;

    std::string fs = CompositorFS();
    // after the #version line, as in PrepareWide
    if (highScale)
        fs.insert(fs.find('\n') + 1, "#define HIGHP\n");

    GLuint shader {};
    if (!OpenGL::CompileVertexFragmentProgram(shader,
            kCompositorVS, fs,
            highScale ? "CompositorShaderHighp" : "CompositorShader",
            {{"vPosition", 0}, {"vTexcoord", 1}},
            {{"oColor", 0}}))
    {
        Log(LogLevel::Warn, "compositor: the %s program didn't build, keeping the one in use\n", highScale ? "highp" : "mediump");
        return;
    }

    GLint bound = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &bound);
    bool wasBound = (GLuint)bound == CompShader;
    glDeleteProgram(CompShader);
    CompShader = shader;
    SetupCompShader();
    glUseProgram(wasBound ? CompShader : (GLuint)bound);
}

// the main draw's two quads (CompVertices 0-11) for an output with [margin] and [shiftY] (see SetRenderSettings)
void GLCompositor::SetupCompVertices(int margin, int shiftY) noexcept
{
    if (margin == 0)
    {
        // all this mess is to prevent bleeding
#define SETVERTEX(i, x, y, offset) \
    CompVertices[i].Position[0] = x; \
    CompVertices[i].Position[1] = y + offset; \
    CompVertices[i].Texcoord[0] = (x + 1.f) * (256.f / 2.f); \
    CompVertices[i].Texcoord[1] = (y + 1.f) * (384.f / 2.f)

        const float padOffset = 1.f/(192*2.f+2.f)*2.f;
        // top screen
        SETVERTEX(0, -1, 1, 0);
        SETVERTEX(1, 1, 0, padOffset);
        SETVERTEX(2, 1, 1, 0);
        SETVERTEX(3, -1, 1, 0);
        SETVERTEX(4, -1, 0, padOffset);
        SETVERTEX(5, 1, 0, padOffset);

        // bottom screen
        SETVERTEX(6, -1, 0, -padOffset);
        SETVERTEX(7, 1, -1, 0);
        SETVERTEX(8, 1, 0, -padOffset);
        SETVERTEX(9, -1, 0, -padOffset);
        SETVERTEX(10, -1, -1, 0);
        SETVERTEX(11, 1, -1, 0);

#undef SETVERTEX
        return;
    }

    // Half 1 over the output's last 192 rows, half 0 over its first 192 + 2 x margin, in clip space of all rows.
    const float rows = 384.f + 2.f + 2.f * margin;
    const float half1Bottom = 1.f - 2.f * 192.f / rows;
    const float half0Top = -1.f + 2.f * (192.f + 2.f * margin) / rows;
    const float top0 = 192.f + (margin - shiftY), bottom0 = -(float)(margin + shiftY);
    auto set = [this](int i, float x, float y, float v)
    {
        CompVertices[i].Position = {x, y};
        CompVertices[i].Texcoord = {(x + 1.f) * (256.f / 2.f), v};
    };
    set(0, -1, 1, 384.f);
    set(1, 1, half1Bottom, 192.f);
    set(2, 1, 1, 384.f);
    set(3, -1, 1, 384.f);
    set(4, -1, half1Bottom, 192.f);
    set(5, 1, half1Bottom, 192.f);

    set(6, -1, half0Top, top0);
    set(7, 1, -1, bottom0);
    set(8, 1, half0Top, top0);
    set(9, -1, half0Top, top0);
    set(10, -1, -1, bottom0);
    set(11, 1, -1, bottom0);
}

GLCompositor::GLCompositor(GLuint compShader) noexcept : CompShader(compShader)
{
    SetupCompShader();

    SetupCompVertices(0, 0);

    // GPU::Comp1x: each half over a whole viewport, in the same order (see DrawHalfAt1x)
    for (int half = 0; half < 2; half++)
    {
        const float xs[6] = {-1, 1, 1, -1, -1, 1};
        const float ys[6] = {1, -1, 1, 1, -1, -1};
        for (int i = 0; i < 6; i++)
        {
            CompVertex& vertex = CompVertices[12 + half * 6 + i];
            vertex.Position = {xs[i], ys[i]};
            vertex.Texcoord = {(xs[i] + 1.f) * (256.f / 2.f), half * 192.f + (ys[i] + 1.f) * (192.f / 2.f)};
        }
    }

    glGenBuffers(1, &CompVertexBufferID);
    glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    glBufferData(GL_ARRAY_BUFFER, sizeof(CompVertices), &CompVertices[0], GL_STATIC_DRAW);

    glGenVertexArrays(1, &CompVertexArrayID);
    glBindVertexArray(CompVertexArrayID);
    glEnableVertexAttribArray(0); // position
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(CompVertex), (void*)(offsetof(CompVertex, Position)));
    glEnableVertexAttribArray(1); // texcoord
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(CompVertex), (void*)(offsetof(CompVertex, Texcoord)));

    glGenFramebuffers(CompScreenOutputFB.size(), &CompScreenOutputFB[0]);

    glGenTextures(1, &CompScreenInputTex);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, CompScreenInputTex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8UI, 256*3 + 1, 192*2, 0, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, NULL);

    // the output textures are made by PrepareOutput, for the buffers that need one

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

GLCompositor::~GLCompositor()
{
    assert(glDeleteFramebuffers != nullptr);

    glDeleteFramebuffers(CompScreenOutputFB.size(), &CompScreenOutputFB[0]);
    glDeleteTextures(1, &CompScreenInputTex);
    glDeleteTextures(CompScreenOutputTex.size(), &CompScreenOutputTex[0]);
    glDeleteFramebuffers(1, &HeldWingsFB);
    glDeleteTextures(1, &HeldWingsTex);
    glDeleteTextures(1, &WingPlanesTex);
    glDeleteTextures(1, &WideWeatherTex);
    FreeHiresCapture();
    FreeFilter2D();
    FreeShadow2D();
    FreeComp1xCheck();
    FreeWideField();
    FreeDepthOut();

    glDeleteVertexArrays(1, &CompVertexArrayID);
    glDeleteBuffers(1, &CompVertexBufferID);

    glDeleteProgram(CompShader);
    glDeleteProgram(CompShaderWide);
    for (std::array<Down3DProgram, 4>& view : Down3D)
    {
        for (Down3DProgram& program : view)
            glDeleteProgram(program.Program);
    }
    glDeleteSamplers(1, &Down3DSampler);
}


GLCompositor::GLCompositor(GLCompositor&& other) noexcept :
    Scale(other.Scale),
    Scale3D(other.Scale3D),
    ViewWidth(other.ViewWidth),
    Margin(other.Margin),
    ShiftX(other.ShiftX),
    ShiftY(other.ShiftY),
    ScreenH(other.ScreenH),
    ScreenW(other.ScreenW),
    CompScaleLoc(other.CompScaleLoc),
    CompHiresCapLoc(other.CompHiresCapLoc),
    CompShaderForHighScale(other.CompShaderForHighScale),
    Down3D(other.Down3D),
    Down3DMode(other.Down3DMode),
    Down3DHiresCapture(other.Down3DHiresCapture),
    Down3DFilter2D(other.Down3DFilter2D),
    AskedScale(other.AskedScale),
    Down3DSampler(other.Down3DSampler),
    OutputCapLogged(other.OutputCapLogged),
    CompShaderWide(other.CompShaderWide),
    CompShaderWideFailed(other.CompShaderWideFailed),
    CompWideScaleLoc(other.CompWideScaleLoc),
    CompWideRatioLoc(other.CompWideRatioLoc),
    CompWideOffsetLoc(other.CompWideOffsetLoc),
    CompWideHiresCapLoc(other.CompWideHiresCapLoc),
    CompWideMarginLoc(other.CompWideMarginLoc),
    CompWideShiftLoc(other.CompWideShiftLoc),
    CompWideTopLoc(other.CompWideTopLoc),
    CompWideWeatherLoc(other.CompWideWeatherLoc),
    WingPlanesTex(other.WingPlanesTex),
    WideWeatherTex(other.WideWeatherTex),
    WingHold(other.WingHold),
    WingCopy(other.WingCopy),
    WingHoldLines(other.WingHoldLines),
    HeldWingsTex(other.HeldWingsTex),
    HeldWingsFB(other.HeldWingsFB),
    HeldWingsW(other.HeldWingsW),
    HeldWingsH(other.HeldWingsH),
    HiresCap(other.HiresCap),
    Filter2D(std::move(other.Filter2D)),
    Shadow(std::move(other.Shadow)),
    OneX(other.OneX),
    WideField(std::move(other.WideField)),
    DepthOut(other.DepthOut),
    CompVertices(other.CompVertices),
    CompShader(other.CompShader),
    CompVertexBufferID(other.CompVertexBufferID),
    CompVertexArrayID(other.CompVertexArrayID),
    CompScreenInputTex(other.CompScreenInputTex),
    CompScreenOutputTex(other.CompScreenOutputTex),
    OutputTexW(other.OutputTexW),
    OutputTexH(other.OutputTexH),
    OutputExternal(other.OutputExternal),
    CompScreenOutputFB(other.CompScreenOutputFB)
{
    other.HeldWingsTex = {};
    other.HeldWingsFB = {};
    other.WingPlanesTex = {};
    other.WideWeatherTex = {};
    other.HiresCap = {};
    other.Filter2D = {};
    other.Shadow = {};
    other.OneX = {};
    other.WideField = {};
    other.DepthOut = {};
    other.CompScreenOutputFB = {};
    other.CompScreenInputTex = {};
    other.CompScreenOutputTex = {};
    other.CompVertexArrayID = {};
    other.CompVertexBufferID = {};
    other.CompShader = {};
    other.CompShaderWide = {};
    for (std::array<Down3DProgram, 4>& view : other.Down3D)
    {
        for (Down3DProgram& program : view)
            program.Program = {};
    }
    other.Down3DSampler = {};
}

GLCompositor& GLCompositor::operator=(GLCompositor&& other) noexcept
{
    if (this != &other)
    {
        Scale = other.Scale;
        Scale3D = other.Scale3D;
        ViewWidth = other.ViewWidth;
        Margin = other.Margin;
        ShiftX = other.ShiftX;
        ShiftY = other.ShiftY;
        ScreenH = other.ScreenH;
        ScreenW = other.ScreenW;
        CompScaleLoc = other.CompScaleLoc;
        CompHiresCapLoc = other.CompHiresCapLoc;
        CompShaderForHighScale = other.CompShaderForHighScale;
        Down3DMode = other.Down3DMode;
        Down3DHiresCapture = other.Down3DHiresCapture;
        Down3DFilter2D = other.Down3DFilter2D;
        AskedScale = other.AskedScale;
        OutputCapLogged = other.OutputCapLogged;
        CompShaderWideFailed = other.CompShaderWideFailed;
        CompWideScaleLoc = other.CompWideScaleLoc;
        CompWideRatioLoc = other.CompWideRatioLoc;
        CompWideOffsetLoc = other.CompWideOffsetLoc;
        CompWideHiresCapLoc = other.CompWideHiresCapLoc;
        CompWideMarginLoc = other.CompWideMarginLoc;
        CompWideShiftLoc = other.CompWideShiftLoc;
        CompWideTopLoc = other.CompWideTopLoc;
        CompWideWeatherLoc = other.CompWideWeatherLoc;
        WingHold = other.WingHold;
        WingCopy = other.WingCopy;
        WingHoldLines = other.WingHoldLines;
        HeldWingsW = other.HeldWingsW;
        HeldWingsH = other.HeldWingsH;
        CompVertices = other.CompVertices;

        // Clean up these resources before overwriting them
        glDeleteProgram(CompShader);
        CompShader = other.CompShader;

        glDeleteProgram(CompShaderWide);
        CompShaderWide = other.CompShaderWide;

        for (std::array<Down3DProgram, 4>& view : Down3D)
        {
            for (Down3DProgram& program : view)
                glDeleteProgram(program.Program);
        }
        Down3D = other.Down3D;

        glDeleteSamplers(1, &Down3DSampler);
        Down3DSampler = other.Down3DSampler;

        glDeleteBuffers(1, &CompVertexBufferID);
        CompVertexBufferID = other.CompVertexBufferID;

        glDeleteVertexArrays(1, &CompVertexArrayID);
        CompVertexArrayID = other.CompVertexArrayID;

        glDeleteTextures(1, &CompScreenInputTex);
        CompScreenInputTex = other.CompScreenInputTex;

        glDeleteTextures(CompScreenOutputTex.size(), &CompScreenOutputTex[0]);
        CompScreenOutputTex = other.CompScreenOutputTex;
        OutputTexW = other.OutputTexW;
        OutputTexH = other.OutputTexH;
        OutputExternal = other.OutputExternal;

        glDeleteFramebuffers(CompScreenOutputFB.size(), &CompScreenOutputFB[0]);
        CompScreenOutputFB = other.CompScreenOutputFB;

        glDeleteTextures(1, &HeldWingsTex);
        HeldWingsTex = other.HeldWingsTex;

        glDeleteFramebuffers(1, &HeldWingsFB);
        HeldWingsFB = other.HeldWingsFB;

        glDeleteTextures(1, &WingPlanesTex);
        WingPlanesTex = other.WingPlanesTex;

        glDeleteTextures(1, &WideWeatherTex);
        WideWeatherTex = other.WideWeatherTex;

        FreeHiresCapture();
        HiresCap = other.HiresCap;

        FreeFilter2D();
        Filter2D = std::move(other.Filter2D);

        FreeShadow2D();
        Shadow = std::move(other.Shadow);

        FreeComp1xCheck();
        OneX = other.OneX;

        FreeWideField();
        WideField = std::move(other.WideField);

        FreeDepthOut();
        DepthOut = other.DepthOut;

        other.DepthOut = {};
        other.HeldWingsTex = {};
        other.HeldWingsFB = {};
        other.WingPlanesTex = {};
        other.WideWeatherTex = {};
        other.HiresCap = {};
        other.Filter2D = {};
        other.Shadow = {};
        other.OneX = {};
        other.WideField = {};
        other.CompScreenOutputFB = {};
        other.CompScreenInputTex = {};
        other.CompScreenOutputTex = {};
        other.CompVertexArrayID = {};
        other.CompVertexBufferID = {};
        other.CompShader = {};
        other.CompShaderWide = {};
        for (std::array<Down3DProgram, 4>& view : other.Down3D)
        {
            for (Down3DProgram& program : view)
                program.Program = {};
        }
        other.Down3DSampler = {};
    }

    return *this;
}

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

bool GLCompositor::PrepareDown3D(bool wide, int mode, bool filter) noexcept
{
    Down3DProgram& program = filter ? Filter2D.Down3D[wide][mode] : Down3D[wide][mode];
    if (program.Program || program.Failed)
        return program.Program != 0;

    // a wide view's has the wide vertex shader too, as in PrepareWide
    std::string vs = kCompositorVS;
    if (wide)
        vs.insert(vs.find('\n') + 1, "#define WIDE\n");

    static const char* const names[2][2] = {
        {"CompositorShaderDown3D", "CompositorShaderWideDown3D"},
        {"CompositorShaderFilter2DDown3D", "CompositorShaderWideFilter2DDown3D"},
    };
    GLuint shader {};
    if (!OpenGL::CompileVertexFragmentProgram(shader,
            vs, Down3DFS(mode, wide, filter),
            names[filter][wide],
            {{"vPosition", 0}, {"vTexcoord", 1}},
            {{"oColor", 0}}))
    {
        const char* what = filter ? "filtered DOWN3D" : "DOWN3D";
        if (mode == 0)
            Log(LogLevel::Warn, "compositor: the %s %s program didn't build, the output stays at the 3D's scale there\n",
                wide ? "wide" : "256", what);
        else
            Log(LogLevel::Warn, "compositor: the %s %s mode %d program didn't build, the capped output uses the exact one\n",
                wide ? "wide" : "256", what, mode);
        program.Failed = true;
        return false;
    }

    program.Program = shader;
    program.ScaleLoc = glGetUniformLocation(shader, "u3DScale");
    program.RatioLoc = glGetUniformLocation(shader, "u3DRatio");
    program.HiresCapLoc = glGetUniformLocation(shader, "uHiresCap");
    if (wide)
    {
        program.WideRatioLoc = glGetUniformLocation(shader, "uWideRatio");
        program.WideOffsetLoc = glGetUniformLocation(shader, "uWideOffset");
        program.WideMarginLoc = glGetUniformLocation(shader, "uWideMargin");
        program.WideShiftLoc = glGetUniformLocation(shader, "uWideShiftX");
        program.WideTopLoc = glGetUniformLocation(shader, "uWideTop");
        program.WideWeatherLoc = glGetUniformLocation(shader, "uWideWeather");
    }
    if (filter)
    {
        program.MapScaleLoc = glGetUniformLocation(shader, "uFilterMapScale");
        program.RowOffsetLoc = glGetUniformLocation(shader, "uFilterRowOffset");
    }

    // the bound program is put back, as in BuildCompShader
    GLint bound = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &bound);
    glUseProgram(shader);
    glUniform1i(glGetUniformLocation(shader, "ScreenTex"), 0);
    glUniform1i(glGetUniformLocation(shader, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(shader, "HiresBankTex"), HiresBankUnit);
    glUniform1i(glGetUniformLocation(shader, "HiresStreamTex"), HiresStreamUnit);
    if (wide)
    {
        // as PrepareWide's, which made the wing planes' texture before the view got wide
        glUniform1i(glGetUniformLocation(shader, "HeldWingsTex"), 2);
        glUniform1i(glGetUniformLocation(shader, "WingPlanesTex"), WingPlanesUnit);
        glUniform1i(glGetUniformLocation(shader, "WideWeatherTex"), WideWeatherUnit);
    }
    if (filter)
        glUniform1i(glGetUniformLocation(shader, "FilterMapTex"), Filter2DMapUnit);
    glUseProgram((GLuint)bound);

    if (mode == 1 || mode == 3)
        MakeDown3DSampler();
    return true;
}

// Bilinear taps for modes 1 and 3; a block never reaches past the 3D's edge, so the wrap mode doesn't matter.
void GLCompositor::MakeDown3DSampler() noexcept
{
    if (Down3DSampler)
        return;
    glGenSamplers(1, &Down3DSampler);
    glSamplerParameteri(Down3DSampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(Down3DSampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glSamplerParameteri(Down3DSampler, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glSamplerParameteri(Down3DSampler, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

bool GLCompositor::PrepareCapped(bool wide, int mode) noexcept
{
    bool built = PrepareDown3D(wide, mode);
    if (Down3DHiresCapture)
        PrepareHiresCaptureDown3D(built ? mode : 0);
    return built;
}

bool GLCompositor::PrepareCappedFilter(bool wide, int mode) noexcept
{
    return PrepareDown3D(wide, mode, true) || (mode != 0 && PrepareDown3D(wide, 0, true));
}

void GLCompositor::SetOutputCap3D(const GPU& gpu) noexcept
{
    int mode = std::clamp(gpu.OutputCap3D, 0, 3);
    bool hiresCapture = gpu.HiresCapture;
    // Identity mode (3) is never capped, and a failed filter draws unfiltered, so the cap needn't wait on its program.
    bool filter2D = gpu.Filter2D != 0 && gpu.Filter2D != 3 && !Filter2D.Failed;
    if (mode == Down3DMode && hiresCapture == Down3DHiresCapture && filter2D == Down3DFilter2D)
        return;

    Down3DMode = mode;
    Down3DHiresCapture = hiresCapture;
    Down3DFilter2D = filter2D;
    // A capped output draws with them from the next frame; SetRenderSettings builds them, or drops the cap while filtered 2D's don't build.
    if (AskedScale != Scale3D)
        SetRenderSettings(AskedScale, Scale3D, ViewWidth, Margin, ShiftX, ShiftY);
}

void GLCompositor::LogOutputCap(const GPU& gpu, int frontendNeed) noexcept
{
    // nothing to say before the renderer's first SetRenderSettings
    if (Scale3D <= 0)
        return;

    OutputCapLogLine line;
    line.Need = OutputNeed(gpu, frontendNeed);
    line.FrontendNeed = frontendNeed;
    line.Scale = Scale;
    line.Scale3D = Scale3D;
    line.ViewWidth = ViewWidth;
    line.Mode = Down3DFilter2D ? Down3DFilterVariant() : Down3DVariant();
    line.AskedMode = gpu.OutputCap3D;
    line.HiresCapture = gpu.HiresCapture ? 1 : 0;
    line.Filter2D = gpu.Filter2D;
    bool anyRatio = OutputAnyRatio(gpu, &line.Ratios);
    // The first reason, in check order: OutputNeed's, then CappedScale's, then SetRenderSettings'.
    if ((gpu.OutputCap & 1) == 0)
        line.Reason = "switch off";
    else if (gpu.Filter2D == 3)
        line.Reason = "filtered 2D identity mode";
    else if (gpu.Shadow2D && !Shadow.Failed && gpu.Shadow2D->MayDraw())
        line.Reason = "GPU 2D shadow";
    else if (line.Need <= 0)
        line.Reason = "need 0";
    else if (line.Need >= Scale3D)
        line.Reason = "need >= scale";
    else if (CappedScale(Scale3D, line.Need, anyRatio) == Scale3D)
        line.Reason = "need above every capped scale";
    else if (Down3D[ViewWidth != 256][0].Failed)
        line.Reason = ViewWidth != 256 ? "wide DOWN3D program failed" : "DOWN3D program failed";
    else if (Down3DFilter2D && Filter2D.Down3D[ViewWidth != 256][Down3DMode].Failed
             && Filter2D.Down3D[ViewWidth != 256][0].Failed)
        line.Reason = ViewWidth != 256 ? "wide filtered DOWN3D program failed" : "filtered DOWN3D program failed";
    else if (Scale == Scale3D)
        line.Reason = "not applied";

    // with the switch off it's said once, whatever the frontend's need does
    if ((gpu.OutputCap & 1) == 0)
    {
        line.Need = line.FrontendNeed = 0;
        line.Ratios = "n/a (switch off)";
    }
    if (line == OutputCapLogged)
        return;
    OutputCapLogged = line;

    const char* source = gpu.OutputCapNeed > 0 ? "outcapneed" : "frontend";
    if (line.Reason)
        Log(LogLevel::Info, "OUTCAP: no cap (%s), output %dx, 3D %dx, outcap %d, outcap3d %d, need %d (%s), frontend need %d, view %d, "
            "hirescap %d, filter2d %d, ratios %s\n",
            line.Reason, Scale, Scale3D, gpu.OutputCap, gpu.OutputCap3D, line.Need, source, frontendNeed, ViewWidth, line.HiresCapture,
            line.Filter2D, line.Ratios);
    else
    {
        // a whole ratio as before ("ratio 2"), another one as a fraction in lowest terms ("ratio 4/3")
        int p, q;
        Down3DRatio(p, q);
        char ratio[24];
        if (q == 1)
            snprintf(ratio, sizeof(ratio), "%d", p);
        else
            snprintf(ratio, sizeof(ratio), "%d/%d", p, q);
        Log(LogLevel::Info, "OUTCAP: capped, output %dx, 3D %dx, ratio %s, outcap3d %d (asked %d), need %d (%s), frontend need %d, view %d, "
            "hirescap %d, filter2d %d, ratios %s\n",
            Scale, Scale3D, ratio, line.Mode, gpu.OutputCap3D, line.Need, source, frontendNeed, ViewWidth, line.HiresCapture,
            line.Filter2D, line.Ratios);
    }
}

void GLCompositor::Down3DRatio(int& p, int& q) const noexcept
{
    int g = std::gcd(Scale3D, Scale);
    p = g > 0 ? Scale3D / g : 1;
    q = g > 0 ? Scale / g : 1;
}

int GLCompositor::CappedScale(int scale, int need, bool anyRatio) noexcept
{
    if (need <= 0)
        return scale;
    // The smallest output scale that's at least the need, at a whole ratio up to 4 or, with anyRatio, one below 2.
    for (int s = need; s < scale; s++)
    {
        if ((scale % s == 0 && scale / s <= 4) || (anyRatio && 2 * s > scale))
            return s;
    }
    return scale;
}

bool GLCompositor::OutputAnyRatio(const GPU& gpu, const char** why) noexcept
{
    // the OUTCAP line's words: "any" or "whole", and why
    bool any = (gpu.OutputCap & 2) != 0 || ((gpu.OutputCap & 4) == 0 && gpu.OutputCapDeband);
    const char* reason = (gpu.OutputCap & 2) != 0 ? "any (forced, outcap bit 2)"
                       : (gpu.OutputCap & 4) != 0 ? "whole (forced, outcap bit 4)"
                       : gpu.OutputCapDeband ? "any (deband on)" : "whole (deband off)";
    if (why)
        *why = reason;
    return any;
}

// What the DOWN3D programs can't draw (GPU 2D shadow composite, filtered 2D identity mode) keeps the output at the 3D's scale.
int GLCompositor::OutputNeed(const GPU& gpu, int frontendNeed) const noexcept
{
    // A shadow that failed to build, or in mode 3 with no layer past the edge, doesn't hold the cap off.
    if ((gpu.OutputCap & 1) == 0 || gpu.Filter2D == 3 || (gpu.Shadow2D && !Shadow.Failed && gpu.Shadow2D->MayDraw()))
        return 0;
    return gpu.OutputCapNeed > 0 ? gpu.OutputCapNeed : frontendNeed;
}

void GLCompositor::SetScaleFactor(int scale) noexcept
{
    SetRenderSettings(scale, scale, ViewWidth, Margin, ShiftX, ShiftY);
}

void GLCompositor::SetRenderSettings(int scale, int scale3D, int viewWidth, int margin, int shiftX, int shiftY) noexcept
{
    // what's asked, which SetOutputCap3D asks for again when what a cap needs changes
    AskedScale = scale;

    // The view's DOWN3D programs for whole ratios up to 4 and ratios between 1 and 2, beside the exact one used as fallback.
    bool wide = viewWidth != 256;
    bool ratioFits = scale >= 1 && scale < scale3D
                     && ((scale3D % scale == 0 && scale3D / scale <= 4) || 2 * scale > scale3D);
    if (scale != scale3D && (!ratioFits || !PrepareDown3D(wide, 0)))
        scale = scale3D;
    if (scale != scale3D)
    {
        PrepareCapped(wide, Down3DMode);
        if (Down3DFilter2D && !PrepareCappedFilter(wide, Down3DMode))
            scale = scale3D;
    }

    // the shift within the view, as the renderer gives it
    shiftX = std::clamp(shiftX, -(viewWidth - 256) / 2, (viewWidth - 256) / 2);
    shiftY = std::clamp(shiftY, -margin, margin);
    if (scale == Scale && scale3D == Scale3D && viewWidth == ViewWidth && margin == Margin && shiftX == ShiftX && shiftY == ShiftY)
        return;

    if (scale != scale3D || Scale != Scale3D)
        Log(LogLevel::Info, "compositor: output at %dx, 3D at %dx\n", scale, scale3D);

    // Hi-res capture copies are at the output scale; the filtered 2D map is at the 3D's, so it stays when only the output scale changes.
    if (scale != Scale)
        FreeHiresBanks();
    if (scale3D != Scale3D)
        FreeFilter2DTextures();
    // by the 3D's scale: the plain program only draws while the output is at it
    if ((scale3D > 8) != CompShaderForHighScale)
        BuildCompShader(scale3D > 8);

    Scale = scale;
    Scale3D = scale3D;
    ViewWidth = viewWidth;
    ShiftX = shiftX;
    ScreenW = viewWidth * scale;
    if (margin != Margin || shiftY != ShiftY)
    {
        Margin = margin;
        ShiftY = shiftY;
        SetupCompVertices(margin, shiftY);
        // the renderer's own buffer stays bound (a margin change is rare, so the glGet is fine)
        GLint arrayBuffer = 0;
        glGetIntegerv(GL_ARRAY_BUFFER_BINDING, &arrayBuffer);
        glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
        glBufferSubData(GL_ARRAY_BUFFER, 0, 12 * sizeof(CompVertex), &CompVertices[0]);
        glBindBuffer(GL_ARRAY_BUFFER, (GLuint)arrayBuffer);
    }
    ScreenH = (384+2 + 2*Margin) * scale;

    // held wings are only reused at the width, margin and scale they were made at
    ResetWingHold();

    // A frontend's textures are at the old size, so the buffers revert to the compositor's own until it passes new ones.
    for (int i = 0; i < 2; i++)
    {
        if (!OutputExternal[i])
            continue;

        glBindFramebuffer(GL_FRAMEBUFFER, CompScreenOutputFB[i]);
        glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, CompScreenOutputTex[i], 0);
        OutputExternal[i] = false;
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
}

// Before drawing into a buffer: without a frontend texture, make the compositor's own at the output's size.
void GLCompositor::PrepareOutput(int buf) noexcept
{
    if (OutputExternal[buf] || (OutputTexW[buf] == ScreenW && OutputTexH[buf] == ScreenH))
        return;

    // unit 0 is bound again before anything is drawn (RenderFrame)
    glActiveTexture(GL_TEXTURE0);
    if (!CompScreenOutputTex[buf])
    {
        glGenTextures(1, &CompScreenOutputTex[buf]);
        glBindTexture(GL_TEXTURE_2D, CompScreenOutputTex[buf]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    else
    {
        glBindTexture(GL_TEXTURE_2D, CompScreenOutputTex[buf]);
    }

    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, ScreenW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    // fill the padding
    u8* zeroPixels = (u8*) calloc(1, ScreenW*2*Scale*4);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, TopRows()*Scale, ScreenW, 2*Scale, GL_RGBA, GL_UNSIGNED_BYTE, zeroPixels);
    free(zeroPixels);

    GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
    glBindFramebuffer(GL_FRAMEBUFFER, CompScreenOutputFB[buf]);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, CompScreenOutputTex[buf], 0);
    glDrawBuffers(1, fbassign);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    OutputTexW[buf] = ScreenW;
    OutputTexH[buf] = ScreenH;
}

void GLCompositor::Stop(const GPU& gpu) noexcept
{
    // A buffer never drawn into has no texture to clear, and its framebuffer isn't complete.
    bool hasOutput = OutputExternal[gpu.FrontBuffer] || CompScreenOutputTex[gpu.FrontBuffer];
    for (int i = 0; hasOutput && i < 2; i++)
    {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[gpu.FrontBuffer]);

        glClear(GL_COLOR_BUFFER_BIT);
    }

    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    ResetWingHold();
    ResetHiresCapture();
    ResetFilter2D();
    ResetShadow2D();
}

void GLCompositor::ResetWingHold() noexcept
{
    WingHold = {};
    WingCopy = {};
    WingHoldLines = {};
}

void GLCompositor::ResetHiresCapture() noexcept
{
    HiresCap.Banks = {};
    for (HiresNativeRows& native : HiresCap.BankNative)
        native.State = {};
    HiresCap.ScratchNative.State = {};
    HiresCap.ShowBank = -1;
    HiresCap.StreamSource = -1;
    HiresCap.LastScreenSwap = -1;
    HiresCap.StreamMissed = false;
}

// Drop the map so nothing from before can be reused, whatever the keys.
void GLCompositor::ResetFilter2D() noexcept
{
    Filter2D.MapPasses = 0;
}

void GLCompositor::ResetShadow2D() noexcept
{
    Shadow.MemGeneration = 0;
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
    int heldW = Margin ? ScreenW : (WingLeft() + WingRight()) * Scale;
    if ((WingCopy[0] || WingCopy[1]) && (HeldWingsW != heldW || HeldWingsH != ScreenH))
    {
        if (!HeldWingsTex)
        {
            glGenTextures(1, &HeldWingsTex);
            glGenFramebuffers(1, &HeldWingsFB);
        }

        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, HeldWingsTex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, heldW, ScreenH, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);

        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, HeldWingsFB);
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, HeldWingsTex, 0);

        HeldWingsW = heldW;
        HeldWingsH = ScreenH;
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

    // The shader reads the held flag from the control words, so RenderFrame uploads this copy over them; the bit is cleared elsewhere.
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
    if (!gpu.WideWeatherFrame)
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

// The field edge carry: wings of rows flagged by control word bit 19 or 20 repeat the output's last two columns as drawn.
void GLCompositor::RunWideField(const GPU& gpu, int backbuf) noexcept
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
    const bool check = (gpu.WideField & 4) != 0;
    WideField.Ran = (left || right) && PrepareWideField(backbuf);
    if (WideField.Ran)
        DrawWideField(backbuf, left != 0, right != 0);
    if (check)
    {
        if (WideField.Ran)
            CheckWideField(backbuf);
        LogWideField(WideField.Ran ? left : 0, WideField.Ran ? right : 0);
    }
}

// RunWideField's draw: the output's edge columns into EdgesTex, then from there into the flagged rows' wings
void GLCompositor::DrawWideField(int backbuf, bool left, bool right) noexcept
{
    WideFieldState& wf = WideField;
    BeginGPUTimer(ComputePass::CompWings);
    const int x0 = WingLeft() * Scale, x1 = x0 + 256 * Scale;
    glBindFramebuffer(GL_READ_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, wf.EdgesFB);
    glBlitFramebuffer(x0, 0, x0 + 2 * Scale, ScreenH, 0, 0, 2 * Scale, ScreenH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBlitFramebuffer(x1 - 2 * Scale, 0, x1, ScreenH, 2 * Scale, 0, wf.EdgesW, ScreenH, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);

    glUseProgram(wf.Program);
    glUniform1i(wf.ScaleLoc, Scale);
    glUniform1i(wf.WingLeftLoc, WingLeft());
    glUniform1i(wf.TopLoc, HalfLineRow(0));
    glUniform1i(wf.SecondLoc, HalfLineRow(1));
    glUniform1uiv(wf.RowsLoc, (GLsizei)wf.Rows.size(), wf.Rows.data());
    glUniform1i(wf.EdgesLoc, WideFieldUnit);
    glActiveTexture(GL_TEXTURE0 + WideFieldUnit);
    glBindTexture(GL_TEXTURE_2D, wf.EdgesTex);
    glViewport(0, 0, ScreenW, ScreenH);
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLint box[4];
    glGetIntegerv(GL_SCISSOR_BOX, box);
    glEnable(GL_SCISSOR_TEST);
    if (left)
    {
        glScissor(0, 0, x0, ScreenH);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    if (right)
    {
        glScissor(x1, 0, ScreenW - x1, ScreenH);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }
    glScissor(box[0], box[1], box[2], box[3]);
    if (!scissor)
        glDisable(GL_SCISSOR_TEST);
    glActiveTexture(GL_TEXTURE1);
    BeginGPUTimer(ComputePass::CompExtra);
}

// Sets up RunWideField's program and edges target at the output's size; false leaves the pass off and the output bound for drawing.
bool GLCompositor::PrepareWideField(int backbuf) noexcept
{
    WideFieldState& wf = WideField;
    if (wf.Failed)
        return false;

    if (!wf.Program)
    {
        if (!OpenGL::CompileVertexFragmentProgram(wf.Program, kHiresCaptureVS, kWideFieldFS, "WideFieldShader",
                {}, {{"oColor", 0}}))
        {
            Log(LogLevel::Error, "WIDEFIELD: the program didn't build, the field edge carry stays off\n");
            wf.Program = 0;
            wf.Failed = true;
            return false;
        }
        wf.ScaleLoc = glGetUniformLocation(wf.Program, "uScale");
        wf.WingLeftLoc = glGetUniformLocation(wf.Program, "uWingLeft");
        wf.TopLoc = glGetUniformLocation(wf.Program, "uTop");
        wf.SecondLoc = glGetUniformLocation(wf.Program, "uSecond");
        wf.RowsLoc = glGetUniformLocation(wf.Program, "uRows");
        wf.EdgesLoc = glGetUniformLocation(wf.Program, "uEdges");
    }

    const int edgesW = 4 * Scale;
    if (wf.EdgesW == edgesW && wf.EdgesH == ScreenH)
        return true;

    glDeleteFramebuffers(1, &wf.EdgesFB);
    glDeleteTextures(1, &wf.EdgesTex);
    wf.EdgesFB = wf.EdgesTex = 0;
    wf.EdgesW = wf.EdgesH = 0;
    wf.EdgesTex = MakeHiresTexture(GL_RGBA8, edgesW, ScreenH);
    glGenFramebuffers(1, &wf.EdgesFB);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, wf.EdgesFB);
    glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, wf.EdgesTex, 0);
    const bool complete = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glActiveTexture(GL_TEXTURE1);
    if (!complete)
    {
        Log(LogLevel::Error, "WIDEFIELD: the edges target is incomplete, the field edge carry stays off\n");
        FreeWideField();
        wf.Failed = true;
        return false;
    }
    wf.EdgesW = edgesW;
    wf.EdgesH = ScreenH;
    return true;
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

// WideField 4: reads the output back and compares each flagged row's wing pixels with the carried edge pixel; synchronous.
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

void GLCompositor::FreeWideField() noexcept
{
    glDeleteFramebuffers(1, &WideField.EdgesFB);
    glDeleteTextures(1, &WideField.EdgesTex);
    glDeleteProgram(WideField.Program);
    WideField.EdgesFB = WideField.EdgesTex = WideField.Program = 0;
    WideField.EdgesW = WideField.EdgesH = 0;
}

void GLCompositor::BeginGPUTimer(int pass) noexcept
{
    if (GPUTimers)
        GPUTimers->BeginGPUTimer(pass);
}

// Starts the output's render pass without its old contents; the main draw covers every pixel except the padding rows.
void GLCompositor::ClearOutput(int mode) noexcept
{
    // glClearBuffer, not glClear, so the clear color other code set stays (the desktop presenter's is opaque black).
    const GLfloat zero[4] = {0.f, 0.f, 0.f, 0.f};
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    if (mode == 2)
    {
        GLenum attachment = GL_COLOR_ATTACHMENT0;
        glInvalidateFramebuffer(GL_DRAW_FRAMEBUFFER, 1, &attachment);

        GLint box[4];
        glGetIntegerv(GL_SCISSOR_BOX, box);
        if (!scissor)
            glEnable(GL_SCISSOR_TEST);
        glScissor(0, TopRows() * Scale, ScreenW, 2 * Scale);
        glClearBufferfv(GL_COLOR, 0, zero);
        glScissor(box[0], box[1], box[2], box[3]);
        if (!scissor)
            glDisable(GL_SCISSOR_TEST);
        return;
    }

    if (scissor)
        glDisable(GL_SCISSOR_TEST);
    glClearBufferfv(GL_COLOR, 0, zero);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
}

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

bool GLCompositor::TakeOutputLayout(int buf, OutputLayout& layout) noexcept
{
    if (!OneX.Drawn[buf])
        return false;
    OneX.Drawn[buf] = false;
    layout.HalvesAt1x = OneX.Halves[buf];
    layout.Scale = OneX.Scale[buf];
    layout.HalfScale = OneX.HalfScale[buf];
    layout.TopWingLines = OneX.TopWingLines[buf];
    layout.TopMargin = OneX.TopMargin[buf];
    layout.HasDepth = OneX.HasDepth[buf];
    layout.Camera = OneX.HasDepth[buf] ? OneX.Camera[buf] : DepthCamera {};
    return true;
}

void GLCompositor::RenderFrame(const GPU& gpu, Renderer3D& renderer) noexcept
{
    int backbuf = gpu.FrontBuffer ^ 1;
    bool hasFramebuffers = gpu.Framebuffer[backbuf][0] && gpu.Framebuffer[backbuf][1];

    // nothing to do while the frontend passes its own output texture
    PrepareOutput(backbuf);

    // Hi-res capture: a bank written since the last Blit loses its copy; folded in every frame so no write is forgotten.
    for (int bank = 0; bank < 4; bank++)
    {
        if (gpu.HiresCapWrites & (1 << bank))
            HiresCap.Banks[bank].Valid = false;
    }

    // before the output is bound, as this can set up the held wings' framebuffer
    bool wingHold = ViewWidth != 256 && hasFramebuffers;
    int topWingLines = 0;
    if (wingHold)
        topWingLines = PrepareWingHold(gpu, backbuf);
    else
        WingHoldLines = {};

    // after the wing hold, which fills CtrlWords when it runs
    bool hiresDisplay = hasFramebuffers && PrepareHiresDisplay(gpu, backbuf, wingHold);

    // before the output is bound too, as this can set up the filter's framebuffers
    int filterPasses = PrepareFilter2D(gpu, hasFramebuffers);
    const Filter2DProgram& filterComp = Filter2D.Comp[ViewWidth != 256];
    // OutputCap: a capped output's program; without the filter's (it turned on this frame) the frame draws unfiltered.
    const bool capped = Scale3D != Scale;
    if (capped && filterPasses > 0 && !Filter2D.Down3D[ViewWidth != 256][Down3DFilterVariant()].Program)
        filterPasses = 0;
    const int capMode = filterPasses > 0 ? Down3DFilterVariant() : Down3DVariant();
    const Down3DProgram& capProgram = filterPasses > 0 ? Filter2D.Down3D[ViewWidth != 256][capMode]
                                                       : Down3D[ViewWidth != 256][capMode];

    // the control words the shader reads are CtrlWords instead of the frame's when either rewrote them
    bool ctrlCopied = wingHold || hiresDisplay;

    // The GPU 2D shadow renderer's passes run before the output is bound; with timers on, each part is its own pass.
    const bool timers = gpu.ComputeTimers || gpu.ComputeSync || gpu.GLTimers;
    GPUTimers = timers ? &renderer : nullptr;
    BeginGPUTimer(ComputePass::CompExtra);
    int shadowLines = PrepareShadow2D(gpu, backbuf, hasFramebuffers, hiresDisplay, ctrlCopied);

    int halvesAt1x = 0, checkHalves = 0;
    SmallHalfDraw smallDraw;
    if (filterPasses > 0)
        smallDraw = {Filter2D.MapScale, capped ? capProgram.ScaleLoc : filterComp.ScaleLoc,
                     capped ? capProgram.RowOffsetLoc : filterComp.RowOffsetLoc};
    else
        smallDraw = {1, capped ? capProgram.ScaleLoc : ViewWidth != 256 ? CompWideScaleLoc : CompScaleLoc, -1};
    if (gpu.Comp1x != 0)
    {
        bool check = gpu.Comp1x == 3;
        int off = Comp1xOn;
        if (!check && !gpu.Comp1xFrontend)
            off = Comp1xOffFront;
        else if (Scale < 2)
            off = Comp1xOffScale;
        else if (gpu.Comp1x == 1 && ViewWidth == 256 && filterPasses == 0)
            off = Comp1xOffView;
        else if (!hasFramebuffers)
            off = Comp1xOffLines;
        else if (filterPasses > 0 && (Scale % smallDraw.DrawScale != 0 || Scale <= smallDraw.DrawScale
                                      || (gpu.Filter2D == 3 && ViewWidth == 256) || (capped && Scale3D % Scale != 0)))
            off = Comp1xOffFilter;
        else if (shadowLines > 0)
            off = Comp1xOffShadow;
        else if (Margin > 0)
            off = Comp1xOffMargin;
        OneX.LogOff[off]++;

        if (off == Comp1xOn)
        {
            int plain = PlainHalves(gpu, backbuf, wingHold, hiresDisplay, ctrlCopied);
            if (check)
                checkHalves = plain;
            else
                halvesAt1x = plain;
            if (plain)
            {
                OneX.LogHalves[plain - 1]++;
                if (filterPasses > 0)
                    OneX.LogFiltered++;
            }
        }
    }
    if (gpu.Comp1x != 3)
        FreeComp1xCheck();

    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);

    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    glViewport(0, 0, ScreenW, ScreenH);

    // GPU::SetWideWeather: the main draw's program's switch for the weather in its wings, set with the upload below
    GLint weatherLoc = -1;
    // TODO: select more shaders (filtering, etc)
    if (capped)
    {
        // GPU::OutputCap: a capped output, with capProgram
        glUseProgram(capProgram.Program);
        glUniform1ui(capProgram.ScaleLoc, Scale);
        int ratioP, ratioQ;
        Down3DRatio(ratioP, ratioQ);
        glUniform2i(capProgram.RatioLoc, ratioP, ratioQ);
        glUniform1i(capProgram.HiresCapLoc, hiresDisplay);
        if (ViewWidth != 256)
        {
            glUniform1f(capProgram.WideRatioLoc, ViewWidth / 256.0f);
            glUniform1i(capProgram.WideOffsetLoc, WingLeft());
            glUniform1i(capProgram.WideMarginLoc, Margin);
            glUniform1i(capProgram.WideShiftLoc, ShiftX);
            glUniform1i(capProgram.WideTopLoc, RowsAbove());
            weatherLoc = capProgram.WideWeatherLoc;
        }
        if (filterPasses > 0)
        {
            glUniform1i(capProgram.MapScaleLoc, Filter2D.MapScale);
            glUniform1i(capProgram.RowOffsetLoc, 0);
        }
    }
    else if (filterPasses > 0)
    {
        glUseProgram(filterComp.Program);
        glUniform1ui(filterComp.ScaleLoc, Scale);
        glUniform1i(filterComp.HiresCapLoc, hiresDisplay);
        glUniform1i(filterComp.MapScaleLoc, Filter2D.MapScale);
        glUniform1i(filterComp.IdentityLoc, gpu.Filter2D == 3);
        glUniform1i(filterComp.RowOffsetLoc, 0);
        if (ViewWidth != 256)
        {
            glUniform1f(filterComp.RatioLoc, ViewWidth / 256.0f);
            glUniform1i(filterComp.OffsetLoc, WingLeft());
            glUniform1i(filterComp.MarginLoc, Margin);
            glUniform1i(filterComp.ShiftLoc, ShiftX);
            glUniform1i(filterComp.TopLoc, RowsAbove());
            weatherLoc = filterComp.WideWeatherLoc;
        }
    }
    else if (ViewWidth == 256)
    {
        glUseProgram(CompShader);
        glUniform1ui(CompScaleLoc, Scale);
        glUniform1i(CompHiresCapLoc, hiresDisplay);
    }
    else
    {
        glUseProgram(CompShaderWide);
        glUniform1ui(CompWideScaleLoc, Scale);
        glUniform1f(CompWideRatioLoc, ViewWidth / 256.0f);
        glUniform1i(CompWideOffsetLoc, WingLeft());
        glUniform1i(CompWideHiresCapLoc, hiresDisplay);
        glUniform1i(CompWideMarginLoc, Margin);
        glUniform1i(CompWideShiftLoc, ShiftX);
        glUniform1i(CompWideTopLoc, RowsAbove());
        weatherLoc = CompWideWeatherLoc;
    }

    // the frame's wing planes, screen planes and control words
    if (hasFramebuffers)
        BeginGPUTimer(ComputePass::CompUpload);

    if (ViewWidth != 256)
    {
        glActiveTexture(GL_TEXTURE2);
        glBindTexture(GL_TEXTURE_2D, HeldWingsTex);

        // the frame's wing planes, which come after each screen's lines in its buffer
        glActiveTexture(GL_TEXTURE0 + WingPlanesUnit);
        glBindTexture(GL_TEXTURE_2D, WingPlanesTex);
        if (hasFramebuffers)
        {
            for (int half = 0; half < 2; half++)
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, half * 192, GPU2D::WingPlanesWords, 192, GL_RGBA_INTEGER,
                                GL_UNSIGNED_BYTE, &gpu.Framebuffer[backbuf][half][GPU2D::AccelWingPlanesStart]);
        }
    }
    // and the weather layer, in frames that have it
    WideWeatherShown = ViewWidth != 256 && hasFramebuffers && PrepareWideWeather(gpu, backbuf);
    glUniform1i(weatherLoc, WideWeatherShown);

    if (hiresDisplay && HiresCap.ShowBank >= 0)
    {
        glActiveTexture(GL_TEXTURE0 + HiresBankUnit);
        glBindTexture(GL_TEXTURE_2D, HiresCap.BankTex[HiresCap.ShowBank]);
    }
    if (hiresDisplay && HiresCap.StreamSource >= 0)
    {
        glActiveTexture(GL_TEXTURE0 + HiresStreamUnit);
        glBindTexture(GL_TEXTURE_2D, HiresCap.StreamSource == HiresStreamScratch
                                     ? HiresCap.ScratchTex : HiresCap.BankTex[HiresCap.StreamSource]);
    }

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, CompScreenInputTex);

    // The control words again, with held lines flagged and the hi-res capture flag only on lines that show an image.
    if (hasFramebuffers)
    {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256*3 + 1, 192, GL_RGBA_INTEGER,
                        GL_UNSIGNED_BYTE, gpu.Framebuffer[backbuf][0].get());
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 192, 256*3 + 1, 192, GL_RGBA_INTEGER,
                        GL_UNSIGNED_BYTE, gpu.Framebuffer[backbuf][1].get());

        if (ctrlCopied)
            glTexSubImage2D(GL_TEXTURE_2D, 0, 256*3, 0, 1, 384, GL_RGBA_INTEGER,
                            GL_UNSIGNED_BYTE, CtrlWords.data());
    }

    // after the upload: the pre-pass reads the frame's planes and the final control words
    if (filterPasses > 0)
    {
        RunFilter2D(gpu, backbuf, hiresDisplay, ctrlCopied, filterPasses);
        glUseProgram(capped ? capProgram.Program : filterComp.Program);
    }

    glActiveTexture(GL_TEXTURE1);
    renderer.SetupAccelFrame();
    // GPU::OutputCap3D 1 and 3: the capped draw's bilinear taps, for this draw only (unbound right after it)
    bool down3DLinear = capped && (capMode == 1 || capMode == 3);
    if (down3DLinear)
        glBindSampler(1, Down3DSampler);

    glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
    glBindVertexArray(CompVertexArrayID);
    // the draw that reads hi-res copies apart, as K1 (docs/plan-gpu-discovery.md) looks at that one
    BeginGPUTimer(hiresDisplay ? ComputePass::CompHires : ComputePass::Comp);
    // in the draw's timer, so an A/B of Comp includes what the clear costs
    if (gpu.CompClear != 0)
        ClearOutput(gpu.CompClear);
    if (halvesAt1x == 0)
    {
        glDrawArrays(GL_TRIANGLES, 0, 4*3);
    }
    else
    {
        // the full halves (vertices 0-5 are half 1's), then the others at 1x (or the map's scale)
        if (!(halvesAt1x & 2))
            glDrawArrays(GL_TRIANGLES, 0, 6);
        if (!(halvesAt1x & 1))
            glDrawArrays(GL_TRIANGLES, 6, 6);
        for (int half = 0; half < 2; half++)
        {
            if (halvesAt1x & (1 << half))
                DrawHalfAt1x(half, half * 194 * Scale, smallDraw);
        }
        EndHalvesAt1x(smallDraw);
    }
    if (down3DLinear)
        glBindSampler(1, 0);
    BeginGPUTimer(ComputePass::CompExtra);

    // what's in the output now, for the frontend (TakeOutputLayout)
    OneX.Halves[backbuf] = halvesAt1x;
    OneX.Scale[backbuf] = Scale;
    OneX.HalfScale[backbuf] = halvesAt1x != 0 ? smallDraw.DrawScale : 1;
    OneX.Drawn[backbuf] = true;
    OneX.TopWingLines[backbuf] = topWingLines;
    OneX.TopMargin[backbuf] = Margin;

    // before anything else draws or reads, with the main draw's state still set
    if (checkHalves != 0 && (OneX.CheckFrames++ % 30) == 0)
        CheckComp1x(backbuf, checkHalves, smallDraw);

    // over the draw, before the held wings are copied, so they hold the shadow's 2D too
    if (shadowLines > 0)
        RunShadow2D(backbuf);

    // Runs over the finished middle, shadow 2D included, before the held wings are copied.
    WideField.Ran = false;
    if (wingHold)
        RunWideField(gpu, backbuf);

    if (wingHold && (WingCopy[0] || WingCopy[1]))
    {
        BeginGPUTimer(ComputePass::CompWings);
        CopyHeldWings(backbuf);
    }

    // after the draw, which shows the copies as they were before this frame's capture
    if (gpu.HiresCapture)
        RunHiresCapture(gpu, backbuf);

    OneX.HasDepth[backbuf] = DepthOut.Tex[backbuf] != 0 && RenderDepth(renderer, backbuf, hiresDisplay, halvesAt1x);
    if (timers)
        renderer.EndGPUTimer();
    GPUTimers = nullptr;
    if (gpu.HiresCaptureDebug)
        LogHiresCapture();
    if (gpu.Filter2DLogging)
        LogFilter2D(gpu, filterPasses);
    if (gpu.Comp1x != 0 && (gpu.SceneStats || gpu.GLTimers || gpu.Comp1x == 3))
        LogComp1x(gpu);

    if (const Shadow2DRecorder* rec = gpu.Shadow2D.get())
    {
        if (shadowLines > 0 && rec->Check && (Shadow.CheckFrames++ % 30) == 0)
            CheckShadow2D(gpu, backbuf);
        if (rec->Logging)
            LogShadow2D(gpu);
    }
}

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

bool GLCompositor::PrepareHiresDisplay(const GPU& gpu, int backbuf, bool ctrlCopied) noexcept
{
    HiresCap.ShowBank = -1;
    HiresCap.StreamSource = -1;
    // Without the pass no copy is valid, and the 2D renderer flags no lines (GPU::Start2DJob).
    if (!gpu.HiresCapture || !RunsHiresCapture(gpu.HiresCaptureDebug))
        return false;

    const HiresCaptureRecord* record = gpu.HiresCapRecord.get();
    u8 stale = record ? record->StaleMask : gpu.NativeCapturedSincePass;
    u8 offsetCapture = record ? record->OffsetMask : 0;

    // debug only, see GPU_CaptureReads.h: the banks whose lines show the copy or stay native
    u8 hiresBanks = 0, nativeBanks = 0;

    int firstBank = -1;
    for (int half = 0; half < 2; half++)
    {
        const u32* fb = gpu.Framebuffer[backbuf][half].get();
        for (int line = 0; line < 192; line++)
        {
            int outLine = half * 192 + line;
            u32& ctrl = CtrlWords[outLine];
            if (!ctrlCopied)
                ctrl = fb[line * (256*3 + 1) + 256*3];

            if (!(ctrl & HiresDisplayFlag))
            {
                ctrl &= ~HiresDisplayBits;
                continue;
            }

            HiresCap.LinesCandidate++;
            int bank = (ctrl >> 5) & 0x3;
            if (firstBank < 0)
                firstBank = bank;

            if (bank == firstBank && HiresCap.BankTex[bank] && HiresCap.Banks[bank].Covers(line) &&
                !(stale & (1 << bank)) && !(offsetCapture & (1 << bank)))
            {
                HiresCap.ShowBank = bank;
                HiresCap.LinesShown++;
                ctrl &= ~(HiresDisplayBits & ~HiresDisplayFlag);
                hiresBanks |= 1 << bank;
            }
            else
            {
                ctrl &= ~HiresDisplayBits;
                nativeBanks |= 1 << bank;
            }
        }
    }

    PrepareHiresStream(gpu, backbuf);

    bool swapped = HiresCap.LastScreenSwap >= 0 && HiresCap.LastScreenSwap != (int)gpu.ScreenSwap;
    HiresCap.LastScreenSwap = gpu.ScreenSwap;
    if (swapped && HiresCap.ShowBank >= 0 && HiresCap.StreamMissed)
    {
        for (u32& ctrl : CtrlWords)
        {
            if (ctrl & HiresDisplayFlag)
            {
                ctrl &= ~HiresDisplayBits;
                HiresCap.LinesShown--;
                HiresCap.LinesSwapNative++;
            }
        }
        HiresCap.ShowBank = -1;
        nativeBanks |= hiresBanks;
        hiresBanks = 0;
    }

    if (gpu.CapReads)
        gpu.CapReads->NoteHiresDisplay(hiresBanks, nativeBanks);

    return HiresCap.ShowBank >= 0 || HiresCap.StreamSource >= 0;
}

// Regular display lines byte-identical to a capture row show its hi-res image: one image per frame, the one most lines match.
void GLCompositor::PrepareHiresStream(const GPU& gpu, int backbuf) noexcept
{
    auto source = [](const HiresNativeRows& native, GLuint tex) -> HiresStream::Source
    {
        if (!tex || !native.State.Valid)
            return {};
        return {native.Words.data(), native.State.RowStart, native.State.Rows};
    };

    HiresStream::Source sources[5];
    for (int i = 0; i < 4; i++)
        sources[i] = source(HiresCap.BankNative[i], HiresCap.BankTex[i]);
    sources[HiresStreamScratch] = source(HiresCap.ScratchNative, HiresCap.ScratchTex);

    const u32* const screens[2] = {gpu.Framebuffer[backbuf][0].get(), gpu.Framebuffer[backbuf][1].get()};
    bool anyDetail;
    int found = HiresStream::FindSource(screens, sources, 5, anyDetail);
    if (found < 0)
    {
        if (anyDetail)
            HiresCap.StreamMissed = true;
        return;
    }

    HiresCap.StreamMissed = false;
    HiresCap.StreamSource = found;
    for (int half = 0; half < 2; half++)
    {
        for (int line = 0; line < 192; line++)
        {
            const u32* fbline = &screens[half][line * HiresStream::LineWords];
            if (HiresStream::IsRegularDisplay(fbline) && sources[found].MatchesLine(fbline, line))
            {
                CtrlWords[half * 192 + line] |= HiresDisplayFlag | HiresStreamBit;
                HiresCap.LinesStream++;
            }
        }
    }
}

// The capture pass: redoes this frame's display capture at the 3D scale into the destination bank's copy, dropping old copies first.
void GLCompositor::RunHiresCapture(const GPU& gpu, int backbuf) noexcept
{
    const HiresCaptureRecord* record = gpu.HiresCapRecord.get();
    if (!record || !record->DstMask)
        return;

    HiresCap.Captures++;

    u32 skip = record->Skip;
    int dst = (record->Layout >> 16) & 0x3;
    int dstRow = ((record->Layout >> 18) & 0x3) * 64;
    int size = (record->Layout >> 20) & 0x3;
    int rows = size * 64;

    if (size == 0)
        skip |= HiresCapSkip_Size;
    else if (dstRow + rows > 256)
        skip |= HiresCapSkip_Wrap;
    else
    {
        for (int line = 0; line < rows; line++)
        {
            if (!record->HasLine(line))
                skip |= HiresCapSkip_Missing;
        }
    }

    if (gpu.HiresCapWritesInCapture & (1 << dst))
        skip |= HiresCapSkip_Written;
    // The check mode runs the pass at 1x to compare with native capture; it only catches lines held across a change.
    if (Scale == 1 && gpu.HiresCaptureDebug < 2)
        skip |= HiresCapSkip_Native1x;
    // OutputCap: a capped output's pass reads the 3D at its own scale, in the main draw's mode.
    int capMode = Down3DVariant();
    if (!skip && Scale3D != Scale)
    {
        if (!PrepareHiresCaptureDown3D(capMode))
            capMode = 0;
        if (capMode == 0 && !PrepareHiresCaptureDown3D(0))
            skip |= HiresCapSkip_Shader;
    }
    else if (!skip && !PrepareHiresCaptureShader())
        skip |= HiresCapSkip_Shader;

    // Source B for each line comes from the bank's copy if valid over the row, else the native words (always for the display FIFO).
    int bankB = -1;
    bool anyPlanes = false, anyNativeB = false;
    u8 hiresBanksB = 0, nativeBanksB = 0; // debug only, see GPU_CaptureReads.h
    if (!skip)
    {
        for (int line = 0; line < rows; line++)
        {
            const HiresCaptureRecord::Line& entry = record->Lines[line];
            u32 capcnt = entry.CaptureCnt;
            u32 mode = (capcnt >> 29) & 0x3;

            bool hiresB = false;
            if (mode != 0 && entry.SrcBPresent)
            {
                int bank = entry.SrcBBank;
                int row = entry.SrcBRow;
                hiresB = !entry.SrcBFIFO && HiresCap.BankTex[bank] && HiresCap.Banks[bank].Covers(row) &&
                         !(record->StaleMask & (1 << bank)) && (bank != dst || row == dstRow + line) &&
                         (bankB < 0 || bank == bankB);
                if (hiresB)
                {
                    bankB = bank;
                    HiresCap.LinesHiresB++;
                    hiresBanksB |= 1 << bank;
                }
                else
                {
                    anyNativeB = true;
                    HiresCap.LinesNativeB++;
                    nativeBanksB |= 1 << bank;
                }
            }
            if (mode != 1 && !(capcnt & (1 << 24)))
                anyPlanes = true;

            HiresCapCtrl[line * 2] = capcnt;
            HiresCapCtrl[line * 2 + 1] = (entry.RenderXPos & 0x1FF) | (hiresB << 9) |
                                         (entry.SrcBPresent << 10) | (entry.SrcBRow << 16);
        }

        if (gpu.CapReads)
            gpu.CapReads->NoteHiresSrcB(hiresBanksB, nativeBanksB);
    }

    for (int bank = 0; bank < 4; bank++)
    {
        if (record->DstMask & (1 << bank))
            HiresCap.Banks[bank].Valid = false;
    }

    if (skip)
    {
        for (int i = 0; i < HiresCapSkipCount; i++)
        {
            if (skip & (1 << i))
                HiresCap.Skips[i]++;
        }
        return;
    }

    BeginGPUTimer(ComputePass::CompHiCap);
    if (!HiresCap.PlanesTex)
        HiresCap.PlanesTex = MakeHiresTexture(GL_RGBA8UI, 256*3 + 2, 192);
    if (!HiresCap.SrcBTex)
        HiresCap.SrcBTex = MakeHiresTexture(GL_R16UI, 256, 192);
    if (!HiresCap.ScratchTex)
        HiresCap.ScratchTex = MakeHiresTexture(GL_R16UI, 256 * Scale, 256 * Scale);
    if (!HiresCap.PassFB)
        glGenFramebuffers(1, &HiresCap.PassFB);

    // only the captured lines, and the planes and source B words only when a line reads them
    glActiveTexture(GL_TEXTURE4);
    glBindTexture(GL_TEXTURE_2D, HiresCap.PlanesTex);
    if (anyPlanes)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256*3, rows, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, record->Planes);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 256*3, 0, 2, rows, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, HiresCapCtrl.data());

    glActiveTexture(GL_TEXTURE5);
    glBindTexture(GL_TEXTURE_2D, HiresCap.SrcBTex);
    if (anyNativeB)
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, rows, GL_RED_INTEGER, GL_UNSIGNED_SHORT, record->SrcB);

    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_2D, bankB >= 0 ? HiresCap.BankTex[bankB] : 0);
    // Units 3 and 8 can still hold the scratch texture from an earlier draw; no texture the pass draws into stays bound.
    glActiveTexture(GL_TEXTURE0 + HiresBankUnit);
    glBindTexture(GL_TEXTURE_2D, 0);
    glActiveTexture(GL_TEXTURE0 + HiresStreamUnit);
    glBindTexture(GL_TEXTURE_2D, 0);

    // The captured rows only, with the viewport; classic GL leaves the scissor test off, so glScissor assumes it is.
    GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, HiresCap.PassFB);
    glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, HiresCap.ScratchTex, 0);
    glDrawBuffers(1, fbassign);
    glViewport(0, dstRow * Scale, 256 * Scale, rows * Scale);

    if (Scale3D != Scale)
    {
        const HiresCaptureState::Down3DShader& shader = HiresCap.Down3D[capMode];
        glUseProgram(shader.Program);
        glUniform1i(shader.ScaleLoc, Scale);
        glUniform1i(shader.WideOffsetLoc, WingLeft());
        glUniform1i(shader.WideTopLoc, RowsAbove());
        glUniform1i(shader.DstRowLoc, dstRow);
        int ratioP, ratioQ;
        Down3DRatio(ratioP, ratioQ);
        glUniform2i(shader.RatioLoc, ratioP, ratioQ);
        // GPU::OutputCap3D 1 and 3's bilinear taps on the 3D's unit, for this pass only, as in the main draw
        bool linear = capMode == 1 || capMode == 3;
        if (linear)
            glBindSampler(1, Down3DSampler);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        if (linear)
            glBindSampler(1, 0);
    }
    else
    {
        glUseProgram(HiresCap.Shader);
        glUniform1i(HiresCap.ScaleLoc, Scale);
        glUniform1i(HiresCap.WideOffsetLoc, WingLeft());
        glUniform1i(HiresCap.WideTopLoc, RowsAbove());
        glUniform1i(HiresCap.DstRowLoc, dstRow);
        glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    // The destination's old image becomes the scratch one for the next frame's stream; the Blit reads the bank as line 192 left it.
    const u8* dstNative = record->DstNativeKept ? (const u8*)record->DstNative : gpu.VRAM[dst];
    std::swap(HiresCap.BankTex[dst], HiresCap.ScratchTex);
    std::swap(HiresCap.BankNative[dst], HiresCap.ScratchNative);
    HiresNativeRows& native = HiresCap.BankNative[dst];
    native.State = {true, dstRow, rows};
    native.Words.resize(256 * 192);
    if (dstRow < 192)
        memcpy(&native.Words[dstRow * 256], &dstNative[dstRow * 512],
               (std::min(dstRow + rows, 192) - dstRow) * 512);

    HiresCap.Banks[dst] = {true, dstRow, rows};
    HiresCap.Passes++;

#ifdef MELONADE_DEBUG_TOOLS
    // Not while capped: the copy comes from the 3D at its own scale, which native capture never matches.
    if (gpu.HiresCaptureDebug >= 2 && Scale == 1 && Scale3D == Scale && (HiresCap.CheckCount++ % 30) == 0)
        CheckHiresCapture(dstNative, dst, dstRow, rows);
#endif

    // Back to what RenderFrame leaves bound, viewport included.
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    glViewport(0, 0, ScreenW, ScreenH);
    glActiveTexture(GL_TEXTURE1);
}

bool GLCompositor::PrepareHiresCaptureShader() noexcept
{
    if (HiresCap.Shader || HiresCap.ShaderFailed)
        return HiresCap.Shader != 0;

    GLuint shader {};
    if (!OpenGL::CompileVertexFragmentProgram(shader,
            kHiresCaptureVS, HiresCaptureFS(),
            "HiresCaptureShader",
            {},
            {{"oWord", 0}}))
    {
        HiresCap.ShaderFailed = true;
        return false;
    }

    HiresCap.Shader = shader;
    HiresCap.ScaleLoc = glGetUniformLocation(shader, "uScale");
    HiresCap.WideOffsetLoc = glGetUniformLocation(shader, "uWideOffset");
    HiresCap.WideTopLoc = glGetUniformLocation(shader, "uWideTop");
    HiresCap.DstRowLoc = glGetUniformLocation(shader, "uDstRow");

    glUseProgram(shader);
    glUniform1i(glGetUniformLocation(shader, "PlanesTex"), 4);
    glUniform1i(glGetUniformLocation(shader, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(shader, "SrcBTex"), 5);
    glUniform1i(glGetUniformLocation(shader, "BankBTex"), 6);
    return true;
}

// OutputCap: the capped pass's program in OutputCap3D mode [mode], tried once; the bound program is put back.
bool GLCompositor::PrepareHiresCaptureDown3D(int mode) noexcept
{
    HiresCaptureState::Down3DShader& shader = HiresCap.Down3D[mode];
    if (shader.Program || shader.Failed)
        return shader.Program != 0;

    GLuint program {};
    if (!OpenGL::CompileVertexFragmentProgram(program,
            kHiresCaptureVS, HiresCaptureDown3DFS(mode),
            "HiresCaptureShaderDown3D",
            {},
            {{"oWord", 0}}))
    {
        Log(LogLevel::Warn, "compositor: the capped hi-res capture program (mode %d) didn't build%s\n", mode,
            mode == 0 ? ", capped captures stay native" : "");
        shader.Failed = true;
        return false;
    }

    shader.Program = program;
    shader.ScaleLoc = glGetUniformLocation(program, "uScale");
    shader.WideOffsetLoc = glGetUniformLocation(program, "uWideOffset");
    shader.WideTopLoc = glGetUniformLocation(program, "uWideTop");
    shader.DstRowLoc = glGetUniformLocation(program, "uDstRow");
    shader.RatioLoc = glGetUniformLocation(program, "u3DRatio");

    GLint bound = 0;
    glGetIntegerv(GL_CURRENT_PROGRAM, &bound);
    glUseProgram(program);
    glUniform1i(glGetUniformLocation(program, "PlanesTex"), 4);
    glUniform1i(glGetUniformLocation(program, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(program, "SrcBTex"), 5);
    glUniform1i(glGetUniformLocation(program, "BankBTex"), 6);
    glUseProgram((GLuint)bound);

    if (mode == 1 || mode == 3)
        MakeDown3DSampler();
    return true;
}

// an integer texture for the capture pass, made on unit 7 so no binding the frame uses changes
GLuint GLCompositor::MakeHiresTexture(GLenum format, int width, int height) noexcept
{
    GLuint texture = 0;
    glGenTextures(1, &texture);
    glActiveTexture(GL_TEXTURE7);
    glBindTexture(GL_TEXTURE_2D, texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, 1, format, width, height);
    glBindTexture(GL_TEXTURE_2D, 0);
    return texture;
}

// the bank copies and the scratch texture are at the scale, so a scale change frees them
void GLCompositor::FreeHiresBanks() noexcept
{
    glDeleteTextures(HiresCap.BankTex.size(), HiresCap.BankTex.data());
    glDeleteTextures(1, &HiresCap.ScratchTex);
    HiresCap.BankTex = {};
    HiresCap.ScratchTex = 0;
    HiresCap.BankNative = {};
    HiresCap.ScratchNative = {};
    ResetHiresCapture();
}

void GLCompositor::FreeHiresCapture() noexcept
{
    FreeHiresBanks();
    glDeleteTextures(1, &HiresCap.PlanesTex);
    glDeleteTextures(1, &HiresCap.SrcBTex);
    glDeleteFramebuffers(1, &HiresCap.PassFB);
    glDeleteProgram(HiresCap.Shader);
    for (HiresCaptureState::Down3DShader& shader : HiresCap.Down3D)
        glDeleteProgram(shader.Program);
    HiresCap.PlanesTex = 0;
    HiresCap.SrcBTex = 0;
    HiresCap.PassFB = 0;
    HiresCap.Shader = 0;
    HiresCap.Down3D = {};
}

// Debug only: once a second, captures, passes, lines showing copies or streams, source B origins and skip reasons.
void GLCompositor::LogHiresCapture() noexcept
{
    static_assert(HiresCapSkipCount == HiresCapSkip_Count);

    s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    if (HiresCap.LogStartNs == 0)
        HiresCap.LogStartNs = now;
    if (now - HiresCap.LogStartNs < 1000000000)
        return;

    const std::array<u32, HiresCapSkipCount>& s = HiresCap.Skips;
    Log(LogLevel::Info, "HIRESCAP scale=%d captures=%u passes=%u shown=%u/%u stream=%u swapnative=%u srcb=%u/%u skip "
        "layout=%u vcount=%u abort=%u nolcdc=%u size=%u wrap=%u missing=%u written=%u 1x=%u shader=%u\n",
        Scale, HiresCap.Captures, HiresCap.Passes, HiresCap.LinesShown, HiresCap.LinesCandidate,
        HiresCap.LinesStream, HiresCap.LinesSwapNative,
        HiresCap.LinesHiresB, HiresCap.LinesHiresB + HiresCap.LinesNativeB,
        s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], s[8], s[9]);

    HiresCap.LogStartNs = now;
    HiresCap.Captures = HiresCap.Passes = 0;
    HiresCap.LinesShown = HiresCap.LinesCandidate = 0;
    HiresCap.LinesStream = HiresCap.LinesSwapNative = 0;
    HiresCap.LinesHiresB = HiresCap.LinesNativeB = 0;
    HiresCap.Skips = {};
}

#ifdef MELONADE_DEBUG_TOOLS
// Check mode (HiresCaptureDebug 2, at 1x): reads the copy back and compares it word for word with native capture.
void GLCompositor::CheckHiresCapture(const u8* bankNative, int bank, int rowStart, int rows) noexcept
{
    // R16UI reads back as GL_RGBA_INTEGER/GL_UNSIGNED_INT, which GLES 3 always allows; the pass framebuffer still has the copy.
    std::vector<u32> texels(256 * rows * 4);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, HiresCap.PassFB);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glReadPixels(0, rowStart, 256, rows, GL_RGBA_INTEGER, GL_UNSIGNED_INT, texels.data());

    const u16* vram = (const u16*)bankNative;
    int mismatches = 0, firstX = -1, firstY = -1;
    u32 firstHires = 0, firstNative = 0;
    for (int y = 0; y < rows; y++)
    {
        for (int x = 0; x < 256; x++)
        {
            u32 hires = texels[(y * 256 + x) * 4];
            u32 native = vram[(rowStart + y) * 256 + x];
            if (hires == native)
                continue;

            if (mismatches++ == 0)
            {
                firstX = x;
                firstY = rowStart + y;
                firstHires = hires;
                firstNative = native;
            }
        }
    }

    Log(LogLevel::Info, "HIRESCAP check bank=%c rows=%d-%d mismatches=%d first=(%d,%d) hires=%04X native=%04X\n",
        'A' + bank, rowStart, rowStart + rows - 1, mismatches, firstX, firstY, firstHires, firstNative);
}
#endif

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
    if (!hasFramebuffers)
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
            bool wingsOnly = (reason == R_MemChanged || reason == R_RotSprite) && wideView && (block[W_Flags] & F_Wide)
                && !held && !hiresShown && !Shadow.Failed && rec->LineReason(block, true, true) == R_None;
            if (wingsOnly)
                reason = R_None;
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

    bool full = Shadow.MemGeneration != rec.Generation;
    rec.ForEachUpload(gpu, full, [&](u32 x, u32 row, u32 width, u32 rows, const u8* source)
    {
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, row, width, rows, GL_RED_INTEGER, GL_UNSIGNED_INT, source);
        bytes += width * rows * 4;
    });
    Shadow.MemGeneration = rec.Generation;
    memset(rec.Dirty, 0, sizeof(rec.Dirty));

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

// Builds two triangles per run of lines alike in covering the wings; affine runs go in AffineQuads, per line past MaxAffineRuns.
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
                        || (next & F_WingsOnly) != (flags & F_WingsOnly))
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

                float x0 = wide ? 0.0f : (float)(offset * scale);
                float x1 = wide ? w : (float)((offset + 256) * scale);
                float y0 = (float)((firstRow + line) * scale);
                float y1 = (float)((firstRow + end) * scale);
                x0 = x0 / w * 2.0f - 1.0f;
                x1 = x1 / w * 2.0f - 1.0f;
                y0 = y0 / h * 2.0f - 1.0f;
                y1 = y1 / h * 2.0f - 1.0f;
                std::vector<float>& quads = hires ? Shadow.AffineQuads : Shadow.Quads;
                if ((flags & F_WingsOnly) && !planes)
                {
                    // The composite leaves the middle to the CPU, so each wing gets a quad; the planes pass does the whole line.
                    float m0 = (float)(offset * scale) / w * 2.0f - 1.0f;
                    float m1 = (float)((offset + 256) * scale) / w * 2.0f - 1.0f;
                    const float wings[24] = {x0, y0, m0, y0, x0, y1, m0, y0, m0, y1, x0, y1,
                                             m1, y0, x1, y0, m1, y1, x1, y0, x1, y1, m1, y1};
                    quads.insert(quads.end(), wings, wings + 24);
                }
                else
                {
                    const float quad[12] = {x0, y0, x1, y0, x0, y1, x1, y0, x1, y1, x0, y1};
                    quads.insert(quads.end(), quad, quad + 12);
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

void GLCompositor::SetOutputTexture(int buf, GLuint texture)
{
    // without a texture the buffer goes back to the compositor's own (see PrepareOutput)
    OutputExternal[buf] = texture != 0;
    // GPU::Comp1x: a layout is only told for a draw into this texture
    OneX.Drawn[buf] = false;

    GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
    glBindFramebuffer(GL_FRAMEBUFFER, CompScreenOutputFB[buf]);
    glFramebufferTexture(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, OutputExternal[buf] ? texture : CompScreenOutputTex[buf], 0);
    glDrawBuffers(1, fbassign);

    // The buffer's own texture isn't needed once a frontend texture replaced it.
    if (OutputExternal[buf] && CompScreenOutputTex[buf])
    {
        glDeleteTextures(1, &CompScreenOutputTex[buf]);
        CompScreenOutputTex[buf] = 0;
        OutputTexW[buf] = OutputTexH[buf] = 0;
    }
}

void GLCompositor::BindOutputTexture(int buf)
{
    glBindTexture(GL_TEXTURE_2D, CompScreenOutputTex[buf]);
}

void GLCompositor::SetOutputDepthTexture(int buf, GLuint texture) noexcept
{
    DepthOut.Tex[buf] = texture;
    // a layout's HasDepth is only told for a draw into this texture, as with the output's
    OneX.HasDepth[buf] = false;
}

void GLCompositor::FreeDepthOut() noexcept
{
    glDeleteFramebuffers(DepthOut.FB.size(), DepthOut.FB.data());
    for (DepthProgram& program : DepthOut.Programs)
        glDeleteProgram(program.Program);
    DepthOut = {};
}

bool GLCompositor::BuildDepthProgram(bool wide) noexcept
{
    std::string vs = kCompositorVS;
    std::string fs = kCompositorDepthFS;
    if (wide)
    {
        vs.insert(vs.find('\n') + 1, "#define WIDE\n");
        fs.insert(fs.find('\n') + 1, "#define WIDE\n");
    }
    DepthProgram& program = DepthOut.Programs[wide];
    if (!OpenGL::CompileVertexFragmentProgram(program.Program, vs, fs, wide ? "CompositorDepthWide" : "CompositorDepth",
                                              {{"vPosition", 0}, {"vTexcoord", 1}}, {{"oColor", 0}}))
    {
        DepthOut.Failed[wide] = true;
        Log(LogLevel::Error, "compositor: the depth program didn't build, so the frontend gets no depth\n");
        return false;
    }

    program.ScaleLoc = glGetUniformLocation(program.Program, "u3DScale");
    program.HiresCapLoc = glGetUniformLocation(program.Program, "uHiresCap");
    program.WideRatioLoc = glGetUniformLocation(program.Program, "uWideRatio");
    program.WideOffsetLoc = glGetUniformLocation(program.Program, "uWideOffset");
    program.WideShiftLoc = glGetUniformLocation(program.Program, "uWideShiftX");
    program.WideTopLoc = glGetUniformLocation(program.Program, "uWideTop");
    program.WideFieldLoc = glGetUniformLocation(program.Program, "uWideField");
    program.WideWeatherLoc = glGetUniformLocation(program.Program, "uWideWeather");
    glUseProgram(program.Program);
    glUniform1i(glGetUniformLocation(program.Program, "ScreenTex"), 0);
    glUniform1i(glGetUniformLocation(program.Program, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(program.Program, "DepthTex"), DepthUnit);
    glUniform1i(glGetUniformLocation(program.Program, "WideWeatherTex"), WideWeatherUnit);
    return true;
}

// The frontend's depth of field: the top half's depth into the buffer's depth texture; true when it holds this frame's depth.
bool GLCompositor::RenderDepth(Renderer3D& renderer, int backbuf, bool hiresDisplay, int halvesAt1x) noexcept
{
    GLuint texture = DepthOut.Tex[backbuf];
    const bool wide = ViewWidth != 256;
    if (!texture || (halvesAt1x & 1) || DepthOut.Failed[wide])
        return false;
    DepthProgram& program = DepthOut.Programs[wide];
    if (!program.Program && !BuildDepthProgram(wide))
        return false;

    if (!DepthOut.FB[backbuf])
        glGenFramebuffers(1, &DepthOut.FB[backbuf]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, DepthOut.FB[backbuf]);
    if (DepthOut.Attached[backbuf] != texture)
    {
        GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
        glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture, 0);
        glDrawBuffers(1, fbassign);
        DepthOut.Attached[backbuf] = texture;
        DepthOut.Complete[backbuf] = glCheckFramebufferStatus(GL_DRAW_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE;
        if (!DepthOut.Complete[backbuf])
            Log(LogLevel::Error, "compositor: the depth output framebuffer is incomplete\n");
    }

    bool drawn = false;
    DepthCamera& camera = OneX.Camera[backbuf];
    camera = {};
    glActiveTexture(GL_TEXTURE0 + DepthUnit);
    if (DepthOut.Complete[backbuf] && renderer.SetupAccelDepth(camera))
    {
        glActiveTexture(GL_TEXTURE1);
        renderer.SetupAccelFrame();
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, CompScreenInputTex);

        glDisable(GL_BLEND);
        glColorMaski(0, GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
        // The main draw's viewport over the whole output: the texture only has the top half's rows, where half 0's quad is.
        glViewport(0, 0, ScreenW, ScreenH);
        glUseProgram(program.Program);
        glUniform1ui(program.ScaleLoc, Scale3D);
        glUniform1i(program.HiresCapLoc, hiresDisplay);
        if (wide)
        {
            glUniform1f(program.WideRatioLoc, ViewWidth / 256.0f);
            glUniform1i(program.WideOffsetLoc, WingLeft());
            glUniform1i(program.WideShiftLoc, ShiftX);
            glUniform1i(program.WideTopLoc, RowsAbove());
            glUniform1i(program.WideFieldLoc, WideField.Ran);
            glUniform1i(program.WideWeatherLoc, WideWeatherShown);
        }
        glBindBuffer(GL_ARRAY_BUFFER, CompVertexBufferID);
        glBindVertexArray(CompVertexArrayID);
        glDrawArrays(GL_TRIANGLES, 6, 6);
        drawn = true;
    }
    glActiveTexture(GL_TEXTURE0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CompScreenOutputFB[backbuf]);
    return drawn;
}

}
