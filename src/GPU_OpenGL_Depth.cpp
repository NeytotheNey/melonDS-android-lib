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

#include <string>

#include "Platform.h"
#include "GPU_OpenGL_shaders.h"
#include "GPU_OpenGL_DepthShaders.h"

namespace melonDS
{

using namespace OpenGL;
using Platform::Log;
using Platform::LogLevel;

void GLCompositor::SetOutputDepthTexture(int buf, GLuint texture) noexcept
{
    DepthOut.Tex[buf] = texture;
    // a layout's HasDepth is only told for a draw into this texture, as with the output's
    OneX.HasDepth[buf] = false;

    // an attached texture outlives its delete, so the framebuffer goes along with the depth
    if (!texture && DepthOut.FB[buf])
    {
        glDeleteFramebuffers(1, &DepthOut.FB[buf]);
        DepthOut.FB[buf] = 0;
        DepthOut.Attached[buf] = 0;
    }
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
    program.WideWeatherLoc = glGetUniformLocation(program.Program, "uWideWeather");
    glUseProgram(program.Program);
    glUniform1i(glGetUniformLocation(program.Program, "ScreenTex"), 0);
    glUniform1i(glGetUniformLocation(program.Program, "_3DTex"), 1);
    glUniform1i(glGetUniformLocation(program.Program, "DepthTex"), DepthUnit);
    glUniform1i(glGetUniformLocation(program.Program, "WideWeatherTex"), WideWeatherUnit);
    return true;
}

// The sun's guard band makes the view wide, so an effect can need the wide programs in a game that isn't.
bool GLCompositor::PrepareDepthEffects() noexcept
{
    bool built = false;
    if (!IsWideTried())
        built = PrepareWide();
    for (bool wide : {false, true})
    {
        if (!DepthOut.Programs[wide].Program && !DepthOut.Failed[wide])
            built |= BuildDepthProgram(wide);
    }
    return built;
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
    // attached every time, as a new texture can have a deleted one's name
    glFramebufferTexture(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, texture, 0);
    if (DepthOut.Attached[backbuf] != texture)
    {
        GLenum fbassign[] = {GL_COLOR_ATTACHMENT0};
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
