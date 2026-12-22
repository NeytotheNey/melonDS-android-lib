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

#ifndef GPU_OPENGL_DEPTHSHADERS_H
#define GPU_OPENGL_DEPTHSHADERS_H

// Only one .cpp may include this header: the strings have external linkage.
namespace melonDS
{
const char* kCompositorDepthFS = R"(#version 320 es

precision highp float;
precision highp int;
precision mediump usampler2D;

// the 3D target's scale, which a capped output's is below
uniform uint u3DScale;
#ifdef WIDE
uniform int uWideOffset;
// the target's rows above DS line 0 (GLCompositor::RowsAbove)
uniform int uWideTop;
// GPU::SetWideWeather: the frame's weather layer, while uWideWeather is set (WeatherPixel)
uniform int uWideWeather;
uniform mediump usampler2D WideWeatherTex;
#endif
uniform int uHiresCap;

uniform usampler2D ScreenTex;
uniform sampler2D _3DTex;
uniform highp sampler2D DepthTex;

smooth in vec2 fTexcoord;

layout(location = 0) out vec4 oColor;

const int NO_DEPTH = 0;
const int BEHIND_3D = 0xFFFFFF;
const int FLAG_2D = 1;
const int FLAG_BEHIND_3D = 2;
const int FLAG_WBUFFER = 4;
const int FLAG_OTHER_CAMERA = 8;
const int FLAG_SUN_SHADOW = 16;
const int FLAG_LIGHT = 32;
const int FLAG_UI = 64;

// (depth, flags)
vec4 EncodeDepth(ivec2 value)
{
    return vec4(float((value.x >> 16) & 255), float((value.x >> 8) & 255), float(value.x & 255),
                float(value.y)) / 255.0;
}

// The 3D at native position (xpos, row) with Fetch3D's maths: depth and flags, BEHIND_3D where transparent, NO_DEPTH under a UI texture.
ivec2 Depth3D(float xpos, float row)
{
#ifdef WIDE
    ivec2 coord = ivec2(floor(vec2(xpos + float(uWideOffset), row) * float(u3DScale)));
#else
    ivec2 coord = ivec2(floor(vec2(xpos, row) * float(u3DScale)));
#endif
    ivec2 size = textureSize(_3DTex, 0);
    if (coord.x < 0 || coord.y < 0 || coord.x >= size.x || coord.y >= size.y)
        return ivec2(BEHIND_3D, FLAG_BEHIND_3D);
    ivec4 bytes = ivec4(floor(texelFetch(DepthTex, coord, 0) * 255.0 + 0.5));
    int wbuffer = bytes.a & FLAG_WBUFFER;
    if (texelFetch(_3DTex, coord, 0).a == 0.0)
        return ivec2(BEHIND_3D, FLAG_BEHIND_3D | wbuffer);
    if ((bytes.a & FLAG_UI) != 0)
        return ivec2(NO_DEPTH, FLAG_2D | FLAG_UI);
    return ivec2(max((bytes.r << 16) | (bytes.g << 8) | bytes.b, 1), bytes.a & (FLAG_WBUFFER | FLAG_OTHER_CAMERA | FLAG_SUN_SHADOW | FLAG_LIGHT));
}

void main()
{
    // Half 0's texture coordinates run from -top to 192 + bottom, and a margin pixel takes its edge line's control word.
#ifdef WIDE
    float row3D = fTexcoord.y + float(uWideTop);
#else
    float row3D = fTexcoord.y;
#endif
    int line = clamp(int(floor(fTexcoord.y)), 0, 191);
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, line), 0));
    int dispmode = mbright.b & 0x3;
    float _3dxpos = float(mbright.a - ((mbright.b & 0x80) * 2));

    ivec2 depth = ivec2(NO_DEPTH, FLAG_2D);
    if (fTexcoord.x < 0.0 || fTexcoord.x >= 256.0 || fTexcoord.y < 0.0 || fTexcoord.y >= 192.0)
    {
        // a wing or margin pixel gets only the 3D (WingPixel), except a wing on a carried row, which shows the edge 2D (CarryToEdge)
#ifdef WIDE
        bool carried = fTexcoord.y >= 0.0 && fTexcoord.y < 192.0
                       && (mbright.b & (fTexcoord.x < 0.0 ? 0x08 : 0x10)) != 0;
        // and a weather sprite's pixel is 2D, as in the middle (the main draw's WeatherPixel)
        bool weather = false;
        if (uWideWeather != 0 && fTexcoord.y >= 0.0 && fTexcoord.y < 192.0)
        {
            int x = int(floor(fTexcoord.x));
            x += x < 0 ? 256 : -256;
            weather = x >= 0 && x < 256 && texelFetch(WideWeatherTex, ivec2(x, line), 0).a != 0u;
        }
#else
        bool carried = false, weather = false;
#endif
        if (!carried && !weather && (mbright.b & 0x20) == 0 && (mbright.b & 0x4) != 0)
            depth = Depth3D(fTexcoord.x + _3dxpos, row3D);
    }
    else if (uHiresCap != 0 && (mbright.r & 0x80) != 0)
    {
        // a hi-res image, which shows no live 3D
    }
    else if (dispmode == 1)
    {
        ivec4 val3 = ivec4(texelFetch(ScreenTex, ivec2(int(fTexcoord.x) + 512, line), 0));
        int compmode = val3.a & 0xF;
        if (compmode == 0 || (compmode >= 2 && compmode <= 4))
            depth = Depth3D(fTexcoord.x + _3dxpos, row3D);
    }

    oColor = EncodeDepth(depth);
}
)";

}

#endif // GPU_OPENGL_DEPTHSHADERS_H
