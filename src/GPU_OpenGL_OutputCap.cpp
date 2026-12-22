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
#include <cstdio>
#include <numeric>
#include <string>

#include "GPU.h"
#include "GPU_Shadow2D.h"
#include "Platform.h"
#include "GPU_OpenGL_shaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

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

bool GLCompositor::OutputAnyRatio(const GPU& gpu, const char** why) const noexcept
{
    // the OUTCAP line's words: "any" or "whole", and why
    bool any = (gpu.OutputCap & 2) != 0 || ((gpu.OutputCap & 4) == 0 && gpu.OutputCapDeband && !IsTegra);
    const char* reason = (gpu.OutputCap & 2) != 0 ? "any (forced, outcap bit 2)"
                       : (gpu.OutputCap & 4) != 0 ? "whole (forced, outcap bit 4)"
                       : (gpu.OutputCapDeband && IsTegra) ? "whole (Tegra)"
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

}
