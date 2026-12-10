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

#ifndef GPU_OPENGL_SHADERS_H
#define GPU_OPENGL_SHADERS_H

namespace melonDS
{
// Unit A's display mode 1 composite of one pixel from the 2D planes and the 3D pixel; shared by the compositor and capture program.
const char* kCompositePixelFS = R"(
ivec4 CompositePixel(ivec4 val1, ivec4 val2, ivec4 val3, ivec4 _3dpix, out bool opaque)
{
    int compmode = val3.a & 0xF;
    int eva, evb, evy;
    opaque = val1.a != 0;

    if (compmode == 4)
    {
        // 3D on top, blending

        if (_3dpix.a > 0)
        {
            eva = (_3dpix.a & 0x1F) + 1;
            evb = 32 - eva;

            val1 = ((_3dpix * eva) + (val1 * evb) + 0x10) >> 5;
            val1 = min(val1, 0x3F);
            opaque = true;
        }
        else
        {
            val1 = val2;
            opaque = val2.a != 0;
        }
    }
    else if (compmode == 1)
    {
        // 3D on bottom, blending

        if (_3dpix.a > 0)
        {
            eva = val3.g;
            evb = val3.b;

            val1 = ((val1 * eva) + (_3dpix * evb) + 0x8) >> 4;
            val1 = min(val1, 0x3F);
            opaque = true;
        }
        else
        {
            val1 = val2;
            opaque = val2.a != 0;
        }
    }
    else if (compmode <= 3)
    {
        // 3D on top, normal/fade

        if (_3dpix.a > 0)
        {
            evy = val3.g;

            val1 = _3dpix;
            if      (compmode == 2) val1 += (((0x3F - val1) * evy) + 0x8) >> 4;
            else if (compmode == 3) val1 -= ((val1 * evy) + 0x7) >> 4;
            opaque = true;
        }
        else
        {
            val1 = val2;
            opaque = val2.a != 0;
        }
    }

    return val1;
}
)";

const char* kCompositorVS = R"(#version 320 es

in vec2 vPosition;
in vec2 vTexcoord;

#ifdef WIDE
uniform float uWideRatio;
// the view shift (GLCompositor::ShiftX): the native 256 starts this many columns right of the output's centred spot
uniform int uWideShiftX;
#endif

smooth out vec2 fTexcoord;

void main()
{
    vec4 fpos;
    fpos.xy = vPosition;
    fpos.z = 0.0;
    fpos.w = 1.0;

    gl_Position = fpos;
#ifdef WIDE
    // spread the native 0..256 over the wide output, what ends up below 0 or past 256 is a wing
    fTexcoord = vec2((vTexcoord.x - 128.0) * uWideRatio + 128.0 - float(uWideShiftX), vTexcoord.y);
#else
    fTexcoord = vTexcoord;
#endif
}
)";

// The compositor's fragment shader is Head + CompositePixel + Main + Entry; the SHADOW2D programs share all but the entry.
const char* kCompositorFS_Nearest_Head = R"(#version 320 es

#if defined(WIDE) || defined(FILTER2D) || defined(SHADOW2D) || defined(HIGHP) || defined(DOWN3D)
// Wide, filtered, above-8x and capped coordinates need more precision than mediump (which can be fp16) has.
precision highp float;
#else
precision mediump float;
#endif
#ifdef SHADOW2D
// VRAM addresses and 32-bit words
precision highp int;
#endif
precision mediump usampler2D;

uniform uint u3DScale;
#ifdef WIDE
uniform int uWideOffset;
// WideMelon camera stage 2: the top half has 192 + 2 * uWideMargin rows, DS line 0 is uWideMargin rows down; 0 is the old layout.
uniform int uWideMargin;
#define WIDE_MARGIN uWideMargin
// The rows above DS line 0: uWideMargin plus the view shift; sizes use uWideMargin, offsets use this.
uniform int uWideTop;
#define WIDE_TOP uWideTop
uniform mediump sampler2D HeldWingsTex;
// Each line's wing planes: planes 0-2 of the left wing's pixel in texels 0-2, the right one's in 3-5.
uniform usampler2D WingPlanesTex;
// The frame's weather layer (unit A's 256 x 192), only read while uWideWeather is set.
uniform int uWideWeather;
uniform usampler2D WideWeatherTex;
#else
#define WIDE_MARGIN 0
#define WIDE_TOP 0
#endif

uniform usampler2D ScreenTex;
uniform sampler2D _3DTex;

// Hi-res display capture: lines flagged in control word bit 7 show these images (bit 5: the stream's); highp, as 0x8000 overflows mediump.
uniform int uHiresCap;
uniform highp usampler2D HiresBankTex;
uniform highp usampler2D HiresStreamTex;

#ifdef FILTER2D
// Filtered 2D: each sub-pixel's native pixel to read planes 0-2 from.
uniform int uFilterMapScale;
uniform int uFilterIdentity;
uniform int uFilterRowOffset;
uniform highp usampler2D FilterMapTex;
#endif

#if defined(SHADOW2D)
// The shadow programs have no varyings: main() sets this first from gl_FragCoord.
vec2 fTexcoord;
#elif defined(FILTER2D) && !defined(WIDE) && !defined(DOWN3D)
// As with the filter off, so the identity mode rounds the same; a capped filtered program never runs that mode.
smooth in mediump vec2 fTexcoord;
#else
smooth in vec2 fTexcoord;
#endif

#if defined(WIDE) && !defined(SHADOW2D)
// the position the middle's code works at: the pixel's own, or a carried wing pixel's edge sub-pixel; main() sets both first
highp vec2 FragXY;
highp vec2 TexXY;
#define FRAG_XY FragXY
#define TEX_XY TexXY
#else
#define FRAG_XY gl_FragCoord.xy
#define TEX_XY fTexcoord
#endif

#ifdef SHADOW2D_PLANES
layout(location = 0) out uvec4 oPlanes;
// the stack without the BGs the composite samples at sub-pixels (GLCompositor::RunShadow2DPlanes)
layout(location = 1) out uvec4 oStack;
#else
layout(location = 0) out vec4 oColor;
#endif
)";

// the rest of the compositor's fragment shader, after kCompositePixelFS
const char* kCompositorFS_Nearest_Main = R"(
ivec4 Fetch3D(float xpos, float ypos)
{
#ifdef WIDE
    // xpos is in native pixels and the 3D target is uWideOffset wider each side; past its edges there's no 3D.
    ivec2 coord = ivec2(floor(vec2(xpos + float(uWideOffset), ypos) * float(u3DScale)));
    if (coord.x < 0 || coord.x >= textureSize(_3DTex, 0).x)
        return ivec4(0);
    return ivec4(texelFetch(_3DTex, coord, 0).bgra * vec4(63,63,63,31));
#else
    return ivec4(texelFetch(_3DTex, ivec2(vec2(xpos, ypos) * float(u3DScale)), 0).bgra
         * vec4(63,63,63,31));
#endif
}

#ifdef WIDE
// The 3D target's row in native rows for this pixel; the top half's rows include the margins.
float Row3D()
{
    if (uWideMargin == 0)
        return mod(fTexcoord.y, 192.0);
    if (gl_FragCoord.y < float((192 + 2 * uWideMargin) * int(u3DScale)))
        return fTexcoord.y + float(uWideTop);
    return fTexcoord.y - 192.0 + float(uWideTop);
}
#define ROW3D Row3D()

// A margin row has no 2D line, so it's drawn as a wing pixel of the nearest line (0 or 191); this is that line, or -1.
int MarginEdge()
{
    if (uWideMargin == 0 || gl_FragCoord.y >= float((192 + 2 * uWideMargin) * int(u3DScale)))
        return -1;
    return fTexcoord.y < 0.0 ? 0 : fTexcoord.y >= 192.0 ? 191 : -1;
}

// The wing side a pixel takes its planes from (0 left, 3 right); a margin pixel uses the half of the width it's in.
int WingSide(int edge)
{
    if (edge >= 0)
        return fTexcoord.x < 128.0 ? 0 : 3;
    return fTexcoord.x < 0.0 ? 0 : 3;
}

// the field edge carry (GPU::WideField) flags in a line's control word, third byte: 0x08 left wing, 0x10 right wing
int CarryBit(bool left)
{
    return left ? 0x08 : 0x10;
}

#ifndef SHADOW2D
// a carried wing pixel takes its sub-pixel of the edge column (0 or 1, 254 or 255 on the right) so dithering keeps its pattern
void CarryToEdge()
{
    highp int scale = int(u3DScale);
    highp int x = int(gl_FragCoord.x);
    highp int nx = x / scale - uWideOffset;
    highp int column = nx < 0 ? (nx & 1) : 254 + (nx & 1);
    highp int sub = x - (x / scale) * scale;
    FragXY.x = float((uWideOffset + column) * scale + sub) + 0.5;
    TexXY.x = float(column) + (float(sub) + 0.5) / float(scale);
}
#endif

// GPU::SetWideWeather: the opaque weather pixel a screen's width from this wing pixel on line [row], returned in [pixel] as plane 0
bool WeatherPixel(int row, out ivec4 pixel)
{
    pixel = ivec4(0);
    if (uWideWeather == 0 || MarginEdge() >= 0)
        return false;
    int x = int(floor(fTexcoord.x));
    x += x < 0 ? 256 : -256;
    if (x < 0 || x >= 256)
        return false;
    ivec4 weather = ivec4(texelFetch(WideWeatherTex, ivec2(x, row >= 192 ? row - 192 : row), 0));
    pixel = ivec4(weather.rgb, 0);
    return weather.a != 0;
}

ivec4 WingPixel(int row, int side)
{
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, row), 0));
    int dispmode = mbright.b & 0x3;

    ivec4 pixel = ivec4(0);
    if ((mbright.b & 0x20) != 0)
    {
        pixel = ivec4(0x3F);
    }
    // a weather sprite's pixel takes the place of the composite (WeatherPixel sets it)
    else if ((mbright.b & 0x4) != 0 && !WeatherPixel(row, pixel))
    {
        ivec4 val1 = ivec4(texelFetch(WingPlanesTex, ivec2(side, row), 0));
        ivec4 val2 = ivec4(texelFetch(WingPlanesTex, ivec2(side + 1, row), 0));
        ivec4 val3 = ivec4(texelFetch(WingPlanesTex, ivec2(side + 2, row), 0));

        // same X scroll as the middle
        float _3dxpos = float(mbright.a - ((mbright.b & 0x80) * 2));
        ivec4 _3dpix = Fetch3D(fTexcoord.x + _3dxpos, Row3D());

        if ((val3.a & 0x10) != 0)
            _3dpix.a = max(_3dpix.a, 1);
        else if (_3dpix.a == 0 && Fetch3D((side == 0 ? 1.5 : 254.5) + _3dxpos, Row3D()).a != 0)
            _3dpix.a = (val3.a & 0xF) == 4 ? 31 : 1;

        bool opaque;
        pixel = CompositePixel(val1, val2, val3, _3dpix, opaque);
    }

    if (dispmode != 0)
    {
        int brightmode = mbright.g >> 6;
        int evy = min(mbright.r & 0x1F, 16);
        if      (brightmode == 1) pixel += ((0x3F - pixel) * evy) >> 4;
        else if (brightmode == 2) pixel -= ((pixel * evy) + 0xF) >> 4;
    }

    return pixel;
}
#else
#define ROW3D mod(fTexcoord.y, 192.0)
#endif

#ifdef FILTER2D
// This sub-pixel's position in the map's rows (no screen gap); fTexcoord can't give it, as fp16 can round into the next native pixel.
highp ivec2 FilterSubPixel()
{
    highp ivec2 coord = ivec2(FRAG_XY);
    coord.y -= uFilterRowOffset;
    highp int scale = int(u3DScale);
    // the top screen's DS lines start WIDE_TOP rows down (only DS lines get here, see main)
    if (coord.y >= (194 + 2 * WIDE_MARGIN) * scale)
        coord.y -= (2 + 2 * WIDE_MARGIN) * scale;
    else
        coord.y -= WIDE_TOP * scale;
#ifdef WIDE
    coord.x -= uWideOffset * scale;
#endif
    return clamp(coord, ivec2(0), ivec2(256 * scale - 1, 384 * scale - 1));
}

// What the sub-pixel reads when the map doesn't move it: the native pixel, except identity mode, which must match filter off to the byte.
ivec2 FilterRowCoord(highp ivec2 native)
{
    return uFilterIdentity != 0 ? ivec2(TEX_XY) : native;
}

// The map texel of the sub-pixel at [scale], by the sub-pixel's center, so every sub-pixel lands in its own native pixel.
highp ivec2 FilterMapCoord(highp ivec2 subPixel, highp int scale)
{
    return (2 * subPixel + 1) * uFilterMapScale / (2 * scale);
}

// Where the sub-pixel reads planes 0-2: the map's entry, unless the line has another display mode (planes 1 and 2 aren't written there).
ivec2 FilterPlaneCoord(highp ivec2 subPixel, highp ivec2 native, ivec2 rowCoord, int dispmode, highp int scale)
{
    // the mask is for Adreno, see the end of kHiresCaptureFS_Main
    highp ivec2 mapCoord = FilterMapCoord(subPixel, scale);
    highp uint entry = texelFetch(FilterMapTex, mapCoord, 0).r;
    highp ivec2 source = ivec2(int(entry & 0xFFu), int((entry >> 8) & 0xFFu) + (native.y >= 192 ? 192 : 0));

    if (source == native)
        return rowCoord;
    if (source.y != native.y && (int(texelFetch(ScreenTex, ivec2(256*3, source.y), 0).b) & 0x3) != dispmode)
        return rowCoord;
    return source;
}

// The 3D pixel at this sub-pixel: exact in the middle-only program, except identity mode repeats the filter-off mediump maths.
ivec4 FilterFetch3D(float xscroll, highp ivec2 subPixel)
{
#ifdef WIDE
    return Fetch3D(TEX_XY.x + xscroll, Row3D());
#else
    if (uFilterIdentity != 0)
    {
        mediump float scroll = xscroll;
        mediump float scale = float(u3DScale);
        mediump vec2 pos = vec2(fTexcoord.x + scroll, mod(fTexcoord.y, 192.0)) * scale;
        return ivec4(texelFetch(_3DTex, ivec2(pos), 0).bgra * vec4(63,63,63,31));
    }

    highp vec2 pos = (vec2(subPixel) + 0.5) / float(u3DScale);
    return Fetch3D(pos.x + xscroll, mod(pos.y, 192.0));
#endif
}
#endif
)";

// the compositor's entry point, after kCompositorFS_Nearest_Main
const char* kCompositorFS_Nearest_Entry = R"(
void main()
{
#ifdef WIDE
    FragXY = gl_FragCoord.xy;
    TexXY = fTexcoord;
    int edge = MarginEdge();
    // a carried wing pixel (CarryToEdge) goes on as a middle one, over a held line too; a margin row has no line, so it doesn't carry
    if (edge >= 0 || fTexcoord.x < 0.0 || fTexcoord.x >= 256.0)
    {
        int row = edge >= 0 ? edge : int(fTexcoord.y);
        ivec4 ctrl = ivec4(texelFetch(ScreenTex, ivec2(256*3, row), 0));
        if (edge < 0 && (ctrl.b & CarryBit(fTexcoord.x < 0.0)) != 0)
            CarryToEdge();
        else
        {
            // a held line (control word bit 13) takes the wings from an earlier output; a uniform bit mask dropped lines 0-31 on Adreno
            if ((ctrl.g & 0x20) != 0)
            {
                ivec2 coord = ivec2(gl_FragCoord.xy);
                int wingW = uWideOffset * int(u3DScale);
                if (uWideMargin == 0 && coord.x >= wingW)
                    coord.x -= 256 * int(u3DScale);
                oColor = vec4(texelFetch(HeldWingsTex, coord, 0).rgb, 1.0);
                return;
            }

            ivec4 wing = WingPixel(row, WingSide(edge));
            wing.rgb <<= 2;
            wing.rgb |= (wing.rgb >> 6);
            oColor = vec4(vec3(wing.bgr) / 255.0, 1.0);
            return;
        }
    }
#endif

#ifdef FILTER2D
    highp ivec2 subPixel = FilterSubPixel();
    highp ivec2 native = subPixel / int(u3DScale);
    ivec2 rowCoord = FilterRowCoord(native);
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, rowCoord.y), 0));
    int dispmode = mbright.b & 0x3;
    ivec2 planeCoord = FilterPlaneCoord(subPixel, native, rowCoord, dispmode, int(u3DScale));
#else
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, int(TEX_XY.y)), 0));
    int dispmode = mbright.b & 0x3;
    ivec2 planeCoord = ivec2(TEX_XY);
#endif
    ivec4 pixel = ivec4(texelFetch(ScreenTex, planeCoord, 0));

    // mbright.a == HOFS bit0..7
    // mbright.b bit7 == HOFS bit8 (sign)
    float _3dxpos = float(mbright.a - ((mbright.b & 0x80) * 2));

    if (uHiresCap != 0 && (mbright.r & 0x80) != 0)
    {
        // a hi-res image's rows are the bank rows; the output has 2 padding lines between halves and wings before the middle
        highp ivec2 coord = ivec2(FRAG_XY);
        int scale = int(u3DScale);
        if (coord.y >= (194 + 2 * WIDE_MARGIN) * scale)
            coord.y -= (194 + 2 * WIDE_MARGIN) * scale;
        else
            coord.y -= WIDE_TOP * scale;
#ifdef WIDE
        coord.x -= uWideOffset * scale;
#endif
        coord = clamp(coord, ivec2(0), ivec2(256 * scale - 1, 192 * scale - 1));

        // unpacked to 6 bits like the native VRAM display line (GPU2D::SoftRenderer::DrawScanline)
        highp uint word;
        if ((mbright.r & 0x20) != 0)
            word = texelFetch(HiresStreamTex, coord, 0).r;
        else
            word = texelFetch(HiresBankTex, coord, 0).r;
        pixel = ivec4(int(word & 0x1Fu) << 1, int((word >> 5) & 0x1Fu) << 1, int((word >> 10) & 0x1Fu) << 1, 0);
    }
    else if (dispmode == 1)
    {
        ivec4 val2 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(256,0), 0));
        ivec4 val3 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(512,0), 0));

        // the 3D pixel, for the compmodes that show 3D (0-4)
        ivec4 _3dpix = ivec4(0);
        if ((val3.a & 0xF) <= 4)
#ifdef FILTER2D
            _3dpix = FilterFetch3D(_3dxpos, subPixel);
#else
            _3dpix = Fetch3D(TEX_XY.x + _3dxpos, ROW3D);
#endif

        bool opaque;
        pixel = CompositePixel(pixel, val2, val3, _3dpix, opaque);
    }

    if (dispmode != 0)
    {
        int brightmode = mbright.g >> 6;
        if (brightmode == 1)
        {
            // up
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel += ((0x3F - pixel) * evy) >> 4;
        }
        else if (brightmode == 2)
        {
            // down
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel -= ((pixel * evy) + 0xF) >> 4;
        }
    }

    pixel.rgb <<= 2;
    pixel.rgb |= (pixel.rgb >> 6);

    // TODO: filters

    oColor = vec4(vec3(pixel.bgr) / 255.0, 1.0);
}
)";

// What the capped compositor and capture program share: the 3D pixels under an output pixel, the alpha test and bilinear taps.
const char* kDown3DTapsFS = R"(
// OutputCap: Scale3D / Scale in lowest terms, p / q; an output pixel spans p / q 3D pixels a side (below 2 when not whole).
uniform highp ivec2 u3DRatio;

// The 3D pixels under output pixel [o] along one axis: first, count, weights in 1/q of a pixel, and the start offset.
struct Span3D
{
    highp int first;
    highp int count;
    highp ivec4 w;
    highp int offset;
};

Span3D Span3DAt(highp int o)
{
    highp int p = u3DRatio.x, q = u3DRatio.y;
    highp int start = o * p, end = start + p;
    Span3D span;
    if (q == 1)
    {
        // a whole ratio, without the divisions
        span.first = start;
        span.count = p;
        span.w = ivec4(greaterThan(ivec4(p), ivec4(0, 1, 2, 3)));
        span.offset = 0;
        return span;
    }
    span.first = start / q;
    span.count = (end - 1) / q - span.first + 1;
    // all four at once: no write to a component picked by a variable, which some mobile compilers get wrong
    highp ivec4 t = ivec4(span.first) + ivec4(0, 1, 2, 3);
    span.w = max(min(ivec4(end), (t + 1) * q) - max(ivec4(start), t * q), ivec4(0));
    span.offset = start - span.first * q;
    return span;
}

// Both axes' spans: the block of 3D pixels at [first], pixel (i, j) weighing wx[i] * wy[j] of the p * p total.
struct Block3D
{
    highp ivec2 first;
    highp ivec2 count;
    highp ivec4 wx;
    highp ivec4 wy;
    highp ivec2 offset;
};

Block3D Block3DAt(highp ivec2 o)
{
    Span3D x = Span3DAt(o.x);
    Span3D y = Span3DAt(o.y);
    Block3D block;
    block.first = ivec2(x.first, y.first);
    block.count = ivec2(x.count, y.count);
    block.wx = x.w;
    block.wy = y.w;
    block.offset = ivec2(x.offset, y.offset);
    return block;
}

// The weight of pixel (i, j) of [block], worked out from the block's start, not read by a variable component index.
highp int BlockWeight(Block3D block, highp int i, highp int j)
{
    highp int p = u3DRatio.x, q = u3DRatio.y;
    highp ivec2 from = block.offset;
    highp ivec2 at = ivec2(i, j) * q;
    highp ivec2 w = min(from + p, at + q) - max(from, at);
    return w.x * w.y;
}

#if DOWN3D_MODE == 3
int Block3DAlphas(Block3D block)
{
    highp vec2 origin = vec2(block.first);
    highp vec2 texel = 1.0 / vec2(textureSize(_3DTex, 0));
    highp vec2 far = vec2(block.count.x == 4 ? 3.0 : block.count.x == 3 ? 2.0 : 1.0,
                          block.count.y == 4 ? 3.0 : block.count.y == 3 ? 2.0 : 1.0);
    vec4 alpha0 = textureGather(_3DTex, (origin + 1.0) * texel, 3);
    bool same = all(equal(alpha0, vec4(alpha0.x)));
    if (far.x != 1.0)
    {
        vec4 alpha1 = textureGather(_3DTex, (origin + vec2(far.x, 1.0)) * texel, 3);
        same = same && all(equal(alpha1, vec4(alpha0.x)));
    }
    if (far.y != 1.0)
    {
        vec4 alpha2 = textureGather(_3DTex, (origin + vec2(1.0, far.y)) * texel, 3);
        same = same && all(equal(alpha2, vec4(alpha0.x)));
    }
    if (far.x != 1.0 && far.y != 1.0)
    {
        vec4 alpha3 = textureGather(_3DTex, (origin + far) * texel, 3);
        same = same && all(equal(alpha3, vec4(alpha0.x)));
    }
    return !same ? 2 : alpha0.x != 0.0 ? 1 : 0;
}

// OutputCap3D 3: only compmode 1 (EVA + EVB above 16) can saturate where 3D shows; those pixels take the exact composite.
bool BlendSaturates(ivec4 val3)
{
    return (val3.a & 0xF) == 1 && val3.g + val3.b > 16;
}
#endif

#if DOWN3D_MODE == 1 || DOWN3D_MODE == 3
// OutputCap3D 1 and 3: the weighted average of [block] as one or few bilinear taps (1 at ratio 2, 4 at ratio 4, 4 at ratio 3).
void BlockTaps(highp int count, highp ivec4 w, out highp vec2 tap, out highp vec2 mass)
{
    if (count == 2)
    {
        tap = vec2(0.5 + float(w.y) / float(w.x + w.y), 0.0);
        mass = vec2(float(w.x + w.y), 0.0);
        return;
    }
    highp float middle = float(w.y) * 0.5;
    mass = vec2(float(w.x) + middle, middle + float(w.z));
    tap = vec2(0.5 + middle / mass.x, 1.5 + float(w.z) / mass.y);
}

highp vec4 Bilinear3DBlock(Block3D block)
{
    highp ivec2 size = textureSize(_3DTex, 0);
    highp vec2 origin = vec2(block.first);
    highp vec2 texel = 1.0 / vec2(size);
    if (u3DRatio.y == 1)
    {
        highp int ratio = u3DRatio.x;
        if (ratio == 2)
            return texture(_3DTex, (origin + 1.0) * texel);

        highp float tapNear = ratio == 4 ? 1.0 : 5.0 / 6.0;
        highp float tapFar = ratio == 4 ? 3.0 : 13.0 / 6.0;
        // summed at highp, as a lowp sum of four could leave lowp's range
        highp vec4 tap0 = texture(_3DTex, (origin + vec2(tapNear, tapNear)) * texel);
        highp vec4 tap1 = texture(_3DTex, (origin + vec2(tapFar, tapNear)) * texel);
        highp vec4 tap2 = texture(_3DTex, (origin + vec2(tapNear, tapFar)) * texel);
        highp vec4 tap3 = texture(_3DTex, (origin + vec2(tapFar, tapFar)) * texel);
        return (tap0 + tap1 + tap2 + tap3) * 0.25;
    }

    highp vec2 tapX, massX, tapY, massY;
    BlockTaps(block.count.x, block.wx, tapX, massX);
    BlockTaps(block.count.y, block.wy, tapY, massY);
    // summed at highp, as above
    highp vec4 sum = texture(_3DTex, (origin + vec2(tapX.x, tapY.x)) * texel) * (massX.x * massY.x);
    if (block.count.x == 3)
        sum += texture(_3DTex, (origin + vec2(tapX.y, tapY.x)) * texel) * (massX.y * massY.x);
    if (block.count.y == 3)
        sum += texture(_3DTex, (origin + vec2(tapX.x, tapY.y)) * texel) * (massX.x * massY.y);
    if (block.count.x == 3 && block.count.y == 3)
        sum += texture(_3DTex, (origin + vec2(tapX.y, tapY.y)) * texel) * (massX.y * massY.y);
    highp float p = float(u3DRatio.x);
    return sum / (p * p);
}
#endif
)";

const char* kCompositorFS_Down3D_Entry = R"(
#if DOWN3D_MODE != 0
// The 3D pixel the output pixel composites, from [block]; the block is all inside the 3D or all past its side.
ivec4 Average3D(Block3D block)
{
    highp ivec2 size = textureSize(_3DTex, 0);
    if (block.first.x < 0 || block.first.x >= size.x)
        return ivec4(0);

#if DOWN3D_MODE == 1 || DOWN3D_MODE == 3
    // The plain average of the block, rounded to a stored 8-bit value, then Fetch3D's conversion in integers (exactly v * 63 / 255).
    highp ivec4 stored = ivec4(Bilinear3DBlock(block).bgra * 255.0 + 0.5);
    return stored * ivec4(63,63,63,31) / 255;
#else
    // Each 3D pixel as Fetch3D reads it, color weighted by alpha so transparent pixels don't darken an edge; no alpha anywhere is no 3D.
    highp ivec3 color = ivec3(0);
    highp int alpha = 0;
    for (highp int j = 0; j < block.count.y; j++)
    {
        for (highp int i = 0; i < block.count.x; i++)
        {
            ivec4 _3dpix = ivec4(texelFetch(_3DTex, block.first + ivec2(i, j), 0).bgra * vec4(63,63,63,31));
            highp int weight = u3DRatio.y == 1 ? _3dpix.a : _3dpix.a * BlockWeight(block, i, j);
            color += _3dpix.rgb * weight;
            alpha += weight;
        }
    }
    if (alpha == 0)
        return ivec4(0);

    highp int n = u3DRatio.x * u3DRatio.x;
    return ivec4((color + alpha / 2) / alpha, (alpha + n / 2) / n);
#endif
}
#endif

#if DOWN3D_MODE == 3
// Block3DAlphas for a block that can be past the 3D's sides; in the 256 view the block ending at column -1 is mixed.
int Down3DAlphas(Block3D block)
{
    if (block.first.x < 0 || block.first.x >= textureSize(_3DTex, 0).x)
    {
#ifdef WIDE
        return 0;
#else
        return block.first.x + block.count.x == 0 ? 2 : 0;
#endif
    }
    return Block3DAlphas(block);
}
#endif

// master brightness and the expansion to 8 bits, as the plain program's main() does them
ivec4 FinishPixel(ivec4 pixel, ivec4 mbright, int dispmode)
{
    if (dispmode != 0)
    {
        int brightmode = mbright.g >> 6;
        int evy = min(mbright.r & 0x1F, 16);
        if      (brightmode == 1) pixel += ((0x3F - pixel) * evy) >> 4;
        else if (brightmode == 2) pixel -= ((pixel * evy) + 0xF) >> 4;
    }

    pixel.rgb <<= 2;
    pixel.rgb |= (pixel.rgb >> 6);
    return pixel;
}

// The output pixel in its half's rows, which are the 3D's: the second half starts at 194 lines; a margin adds rows to the top.
highp ivec2 OutputPixel()
{
    highp int scale = int(u3DScale);
    highp ivec2 base = ivec2(FRAG_XY);
    if (base.y >= (194 + 2 * WIDE_MARGIN) * scale)
        base.y -= (194 + 2 * WIDE_MARGIN - WIDE_TOP) * scale;
    return base;
}

// the 3D's scale, u3DScale * p / q, which is whole
highp int Scale3D()
{
    return int(u3DScale) * u3DRatio.x / u3DRatio.y;
}

#ifdef WIDE
// the 3D pixel at texel [coord] of the 3D as Fetch3D reads it, with no 3D past its sides
ivec4 Fetch3DTexel(highp ivec2 coord)
{
    if (coord.x < 0 || coord.x >= textureSize(_3DTex, 0).x)
        return ivec4(0);
    return ivec4(texelFetch(_3DTex, coord, 0).bgra * vec4(63,63,63,31));
}

// WingPixel's composite from the wing's planes and one 3D pixel; [edge] says whether the edge's 3D has alpha at its probe.
ivec4 WingComposite(ivec4 val1, ivec4 val2, ivec4 val3, ivec4 _3dpix, bool edge)
{
    if ((val3.a & 0x10) != 0)
        _3dpix.a = max(_3dpix.a, 1);
    else if (_3dpix.a == 0 && edge)
        _3dpix.a = (val3.a & 0xF) == 4 ? 31 : 1;

    bool opaque;
    return CompositePixel(val1, val2, val3, _3dpix, opaque);
}

// The wing pixel in 8 bits (bgr): averaged over sub-pixels, or one 3D pixel in modes 1 to 3 where the alphas and probe agree.
ivec3 WingDown3D(int row, int side)
{
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, row), 0));
    int dispmode = mbright.b & 0x3;

    if ((mbright.b & 0x20) != 0)
        return FinishPixel(ivec4(0x3F), mbright, dispmode).bgr;
    if ((mbright.b & 0x4) == 0)
        return FinishPixel(ivec4(0), mbright, dispmode).bgr;
    // a weather sprite's pixel covers the whole output pixel, which is inside one native pixel
    ivec4 weather;
    if (WeatherPixel(row, weather))
        return FinishPixel(weather, mbright, dispmode).bgr;

    ivec4 val1 = ivec4(texelFetch(WingPlanesTex, ivec2(side, row), 0));
    ivec4 val2 = ivec4(texelFetch(WingPlanesTex, ivec2(side + 1, row), 0));
    ivec4 val3 = ivec4(texelFetch(WingPlanesTex, ivec2(side + 2, row), 0));

    // same X scroll as the middle
    highp int xscroll = mbright.a - ((mbright.b & 0x80) * 2);
    highp int scale3D = Scale3D();
    Block3D block = Block3DAt(OutputPixel());
    block.first.x += xscroll * scale3D;
    // the edge's probe column, one native pixel in, as Fetch3D finds it at the full scale
    highp int probeX = int(floor(((side == 0 ? 1.5 : 254.5) + float(xscroll + uWideOffset)) * float(scale3D)));

#if DOWN3D_MODE != 0
    bool exact = false;
#if DOWN3D_MODE == 3
    // A blend that can saturate is exact too; DrawWingPlanes gives no wing compmode 1 today, so this is a guard.
    exact = Down3DAlphas(block) == 2 || BlendSaturates(val3);
#endif
    if (!exact)
    {
        ivec4 _3dpix = Average3D(block);
        int probed = 0;
        if ((val3.a & 0x10) == 0 && _3dpix.a == 0)
        {
            // how many of the block's rows have 3D at the probe: modes 1 and 2 only ask whether any does
            for (highp int j = 0; j < block.count.y; j++)
            {
                probed += Fetch3DTexel(ivec2(probeX, block.first.y + j)).a != 0 ? 1 : 0;
#if DOWN3D_MODE != 3
                if (probed != 0)
                    break;
#endif
            }
#if DOWN3D_MODE == 3
            exact = probed != 0 && probed != block.count.y;
#endif
        }
        if (!exact)
            return FinishPixel(WingComposite(val1, val2, val3, _3dpix, probed != 0), mbright, dispmode).bgr;
    }
#endif

    highp ivec3 sum = ivec3(0);
    for (highp int j = 0; j < block.count.y; j++)
    {
        for (highp int i = 0; i < block.count.x; i++)
        {
            highp ivec2 sub = block.first + ivec2(i, j);
            ivec4 _3dpix = Fetch3DTexel(sub);
            bool edge = (val3.a & 0x10) == 0 && _3dpix.a == 0 && Fetch3DTexel(ivec2(probeX, sub.y)).a != 0;
            ivec3 color = FinishPixel(WingComposite(val1, val2, val3, _3dpix, edge), mbright, dispmode).bgr;
            sum += u3DRatio.y == 1 ? color : color * BlockWeight(block, i, j);
        }
    }

    highp int n = u3DRatio.x * u3DRatio.x;
    return (sum + n / 2) / n;
}
#endif

// A middle sub-pixel's 3D pixel, [base] + (i, j) at the 3D's scale, as the full-scale draw reads it.
ivec4 SubPixel3D(highp ivec2 base, highp int i, highp int j, highp int xscroll)
{
    highp int scale3D = Scale3D();
#ifdef WIDE
    return Fetch3DTexel(base + ivec2(i + xscroll * scale3D, j));
#else
    // The full-scale draw's fTexcoord at this sub-pixel's center, then its Fetch3D.
    highp float _3dxpos = float(xscroll);
    highp float scale3DF = float(scale3D);
    highp vec2 pos = (vec2(base + ivec2(i, j)) + 0.5) / scale3DF;
#ifdef FILTER2D
    pos.y = mod(pos.y, 192.0);
#endif
    return ivec4(texelFetch(_3DTex, ivec2(vec2(pos.x + _3dxpos, pos.y) * scale3DF), 0).bgra
                 * vec4(63,63,63,31));
#endif
}

#ifdef FILTER2D
// A filtered pixel whose sub-pixels read different planes: each sub-pixel as the full-scale filtered draw makes it, averaged.
ivec3 FilterDown3D(ivec4 mbright, int dispmode, highp ivec2 sub0, highp ivec2 native, Block3D block, highp int xscroll)
{
    highp int scale3D = Scale3D();
    highp ivec3 sum = ivec3(0);
    for (highp int j = 0; j < block.count.y; j++)
    {
        for (highp int i = 0; i < block.count.x; i++)
        {
            ivec2 planeCoord = FilterPlaneCoord(sub0 + ivec2(i, j), native, native, dispmode, scale3D);
            ivec4 pixel = ivec4(texelFetch(ScreenTex, planeCoord, 0));
            if (dispmode == 1)
            {
                ivec4 val2 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(256,0), 0));
                ivec4 val3 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(512,0), 0));
                ivec4 _3dpix = ivec4(0);
                if ((val3.a & 0xF) <= 4)
                    _3dpix = SubPixel3D(block.first, i, j, xscroll);

                bool opaque;
                pixel = CompositePixel(pixel, val2, val3, _3dpix, opaque);
            }
            ivec3 color = FinishPixel(pixel, mbright, dispmode).bgr;
            sum += u3DRatio.y == 1 ? color : color * BlockWeight(block, i, j);
        }
    }

    highp int n = u3DRatio.x * u3DRatio.x;
    return (sum + n / 2) / n;
}
#endif

#if DOWN3D_MODE == 0 || DOWN3D_MODE == 3
// The exact composite of a middle pixel's 3D compmodes: each sub-pixel's 3D as the full-scale draw reads it, weighted average.
ivec3 MiddleDown3D(ivec4 pixel, ivec4 val2, ivec4 val3, ivec4 mbright, int dispmode, Block3D block, highp int xscroll)
{
    highp ivec3 sum = ivec3(0);
    for (highp int j = 0; j < block.count.y; j++)
    {
        for (highp int i = 0; i < block.count.x; i++)
        {
            ivec4 _3dpix = SubPixel3D(block.first, i, j, xscroll);

            bool opaque;
            ivec3 color = FinishPixel(CompositePixel(pixel, val2, val3, _3dpix, opaque), mbright, dispmode).bgr;
            sum += u3DRatio.y == 1 ? color : color * BlockWeight(block, i, j);
        }
    }

    highp int n = u3DRatio.x * u3DRatio.x;
    return (sum + n / 2) / n;
}
#endif

void main()
{
#ifdef WIDE
    FragXY = gl_FragCoord.xy;
    TexXY = fTexcoord;
    int edge = MarginEdge();
    // a carried wing pixel goes on as a middle one, as in kCompositorFS_Nearest_Entry
    if (edge >= 0 || fTexcoord.x < 0.0 || fTexcoord.x >= 256.0)
    {
        int row = edge >= 0 ? edge : int(fTexcoord.y);
        ivec4 ctrl = ivec4(texelFetch(ScreenTex, ivec2(256*3, row), 0));
        if (edge < 0 && (ctrl.b & CarryBit(fTexcoord.x < 0.0)) != 0)
            CarryToEdge();
        else
        {
            // a held line takes the wings from an earlier frame's output at this scale, as in kCompositorFS_Nearest_Entry, margins too
            if ((ctrl.g & 0x20) != 0)
            {
                highp ivec2 coord = ivec2(gl_FragCoord.xy);
                highp int wingW = uWideOffset * int(u3DScale);
                if (uWideMargin == 0 && coord.x >= wingW)
                    coord.x -= 256 * int(u3DScale);
                oColor = vec4(texelFetch(HeldWingsTex, coord, 0).rgb, 1.0);
                return;
            }

            oColor = vec4(vec3(WingDown3D(row, WingSide(edge))) / 255.0, 1.0);
            return;
        }
    }
#endif

    highp int scale3D = Scale3D();
#ifdef FILTER2D
    highp ivec2 outSub = FilterSubPixel();
    Block3D mapBlock = Block3DAt(outSub);
    highp ivec2 sub0 = mapBlock.first;
    highp ivec2 native = outSub / int(u3DScale);
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, native.y), 0));
    int dispmode = mbright.b & 0x3;
    ivec2 planeCoord = FilterPlaneCoord(sub0, native, native, dispmode, scale3D);
    bool samePlanes = true;
    if ((int(u3DScale) % uFilterMapScale != 0 || scale3D % uFilterMapScale != 0)
        && FilterMapCoord(sub0, scale3D) != FilterMapCoord(sub0 + mapBlock.count - 1, scale3D))
    {
        for (highp int j = 0; j < mapBlock.count.y; j++)
        {
            for (highp int i = 0; i < mapBlock.count.x; i++)
            {
                if (FilterPlaneCoord(sub0 + ivec2(i, j), native, native, dispmode, scale3D) != planeCoord)
                    samePlanes = false;
            }
        }
    }
    // the exact composites' (SubPixel3D's) base: in the 256 view the map's rows, as FilterFetch3D's
#ifdef WIDE
    Block3D base3D = Block3DAt(OutputPixel());
#else
    Block3D base3D = mapBlock;
#endif
#else
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, int(TEX_XY.y)), 0));
    int dispmode = mbright.b & 0x3;
    ivec2 planeCoord = ivec2(TEX_XY);
#endif
    ivec4 pixel = ivec4(texelFetch(ScreenTex, planeCoord, 0));

    if (uHiresCap != 0 && (mbright.r & 0x80) != 0)
    {
        // from a hi-res image at the output's scale, as in kCompositorFS_Nearest_Entry
        highp ivec2 coord = ivec2(FRAG_XY);
        highp int scale = int(u3DScale);
        if (coord.y >= (194 + 2 * WIDE_MARGIN) * scale)
            coord.y -= (194 + 2 * WIDE_MARGIN) * scale;
        else
            coord.y -= WIDE_TOP * scale;
#ifdef WIDE
        coord.x -= uWideOffset * scale;
#endif
        coord = clamp(coord, ivec2(0), ivec2(256 * scale - 1, 192 * scale - 1));

        highp uint word;
        if ((mbright.r & 0x20) != 0)
            word = texelFetch(HiresStreamTex, coord, 0).r;
        else
            word = texelFetch(HiresBankTex, coord, 0).r;
        pixel = ivec4(int(word & 0x1Fu) << 1, int((word >> 5) & 0x1Fu) << 1, int((word >> 10) & 0x1Fu) << 1, 0);
    }
#ifdef FILTER2D
    else if (!samePlanes)
    {
        highp int xscroll = mbright.a - ((mbright.b & 0x80) * 2);
        oColor = vec4(vec3(FilterDown3D(mbright, dispmode, sub0, native, base3D, xscroll)) / 255.0, 1.0);
        return;
    }
#endif
    else if (dispmode == 1)
    {
        ivec4 val2 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(256,0), 0));
        ivec4 val3 = ivec4(texelFetch(ScreenTex, planeCoord + ivec2(512,0), 0));

        // the compmodes that show 3D (0-4)
        ivec4 _3dpix = ivec4(0);
        if ((val3.a & 0xF) <= 4)
        {
            // mbright.a == HOFS bit0..7, mbright.b bit7 == HOFS bit8 (sign)
            highp int xscroll = mbright.a - ((mbright.b & 0x80) * 2);
            // The 3D pixels under the output pixel, in its half's rows (also with the filter), and the block they read.
            Block3D halfBlock = Block3DAt(OutputPixel());
            Block3D block = halfBlock;
            block.first.x += xscroll * scale3D;
#ifndef FILTER2D
            Block3D base3D = halfBlock;
#endif

#if DOWN3D_MODE == 3
            // No alpha is no 3D, one alpha all over is the bilinear average, unless the blend can saturate: then the exact composite.
            int alphas = Down3DAlphas(block);
            if (alphas == 1 && BlendSaturates(val3))
                alphas = 2;
            if (alphas == 1)
                _3dpix = Average3D(block);
            else if (alphas == 2)
            {
                oColor = vec4(vec3(MiddleDown3D(pixel, val2, val3, mbright, dispmode, base3D, xscroll)) / 255.0, 1.0);
                return;
            }
#elif DOWN3D_MODE != 0
            _3dpix = Average3D(block);
#else
            oColor = vec4(vec3(MiddleDown3D(pixel, val2, val3, mbright, dispmode, base3D, xscroll)) / 255.0, 1.0);
            return;
#endif
        }

        bool opaque;
        pixel = CompositePixel(pixel, val2, val3, _3dpix, opaque);
    }

    pixel = FinishPixel(pixel, mbright, dispmode);
    oColor = vec4(vec3(pixel.bgr) / 255.0, 1.0);
}
)";

// Hi-res display capture: the capture pass redoes a frame's display capture at the 3D scale into a GL_R16UI bank copy.
const char* kHiresCaptureVS = R"(#version 320 es

void main()
{
    vec2 pos = vec2(float((gl_VertexID & 1) << 2), float((gl_VertexID & 2) << 1)) - 1.0;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)";

// The capture fragment shader makes the bank word DoCapture would make for this hi-res texel, with the same integer maths.
const char* kHiresCaptureFS_Head = R"(#version 320 es

precision highp float;
precision highp int;
precision highp sampler2D;
precision highp usampler2D;

uniform int uScale;
uniform int uWideOffset;    // native columns the 3D target has on each side of the middle 256
uniform int uWideTop;       // and the rows above DS line 0 (camera stage 2, with the view shift), 0 without a margin
uniform int uDstRow;        // the bank row the capture starts at

// Per capture line: the 3 planes (columns 0-767) as GPU::HiresCapRecord has them, then DISPCAPCNT and the line's info.
uniform usampler2D PlanesTex;
uniform sampler2D _3DTex;
uniform usampler2D SrcBTex;     // the native source B words of each line
uniform usampler2D BankBTex;    // the hi-res copy of the source B bank, for lines that use it

layout(location = 0) out uvec4 oWord;
)";

const char* kHiresCaptureFS_Main = R"(
// The 3D pixel at hi-res column x and line y as 6-bit color and 5-bit alpha as the readbacks decode it; no 3D outside the middle 256.
ivec4 Fetch3DCapture(int x, int y)
{
    if (x < 0 || x >= 256 * uScale)
        return ivec4(0);

    vec4 texel = texelFetch(_3DTex, ivec2(x + uWideOffset * uScale, y + uWideTop * uScale), 0);
    return ivec4(round(texel.bgra * 255.0)) >> ivec4(2, 2, 2, 3);
}

#ifdef DOWN3D

// Fetch3DCapture at the 3D's scale: column x of the middle 256 and line y, both at [scale3D]
ivec4 Fetch3DCaptureAt(int x, int y, int scale3D)
{
    if (x < 0 || x >= 256 * scale3D)
        return ivec4(0);

    vec4 texel = texelFetch(_3DTex, ivec2(x + uWideOffset * scale3D, y + uWideTop * scale3D), 0);
    return ivec4(round(texel.bgra * 255.0)) >> ivec4(2, 2, 2, 3);
}

#if DOWN3D_MODE != 0
// The 3D pixel source A composites in modes 1 to 3, from [block], decoded as Fetch3DCapture decodes it.
ivec4 Average3DCapture(int x, int y, Block3D block, int scale3D)
{
    if (x < 0 || x >= 256 * scale3D)
        return ivec4(0);

#if DOWN3D_MODE == 1 || DOWN3D_MODE == 3
    block.first = ivec2(x + uWideOffset * scale3D, y + uWideTop * scale3D);
    vec4 average = Bilinear3DBlock(block);
    return ivec4(average.bgra * 255.0 + 0.5) >> ivec4(2, 2, 2, 3);
#else
    ivec3 color = ivec3(0), plain = ivec3(0);
    int alpha = 0;
    for (int j = 0; j < block.count.y; j++)
    {
        for (int i = 0; i < block.count.x; i++)
        {
            ivec4 _3dpix = Fetch3DCaptureAt(x + i, y + j, scale3D);
            int weight = u3DRatio.y == 1 ? 1 : BlockWeight(block, i, j);
            color += _3dpix.rgb * (_3dpix.a * weight);
            plain += _3dpix.rgb * weight;
            alpha += _3dpix.a * weight;
        }
    }

    int n = u3DRatio.x * u3DRatio.x;
    if (alpha == 0)
        return ivec4((plain + n / 2) / n, 0);
    return ivec4((color + alpha / 2) / alpha, (alpha + n / 2) / n);
#endif
}
#endif

// Source A of the texel at [frag], capture line [line] and native column [x], all at the output's scale.
void SourceADown3D(ivec2 frag, int row, int x, int line, uint capcnt, int xscroll, out ivec4 colA, out bool alphaA)
{
    int scale3D = uScale * u3DRatio.x / u3DRatio.y;
    Block3D block = Block3DAt(ivec2(frag.x, row));
    int x3d = block.first.x + xscroll * scale3D;
    int y3d = block.first.y;
    bool only3D = (capcnt & (1u << 24)) != 0u;

    ivec4 val1 = ivec4(0), val2 = ivec4(0), val3 = ivec4(0);
    if (!only3D)
    {
        val1 = ivec4(texelFetch(PlanesTex, ivec2(x, line), 0));
        val2 = ivec4(texelFetch(PlanesTex, ivec2(x + 256, line), 0));
        val3 = ivec4(texelFetch(PlanesTex, ivec2(x + 512, line), 0));

        // a compmode that doesn't show 3D is the same in every sub-pixel
        if ((val3.a & 0xF) > 4)
        {
            colA = CompositePixel(val1, val2, val3, ivec4(0), alphaA);
            return;
        }
    }

#if DOWN3D_MODE != 0
    bool exact = false;
#if DOWN3D_MODE == 3
    // Past the middle 256 there's no 3D; one alpha all over is exact too where the blend can saturate.
    if (x3d >= 0 && x3d < 256 * scale3D)
    {
        Block3D texels = block;
        texels.first = ivec2(x3d + uWideOffset * scale3D, y3d + uWideTop * scale3D);
        int alphas = Block3DAlphas(texels);
        exact = alphas == 2 || (alphas == 1 && BlendSaturates(val3));
    }
#endif
    if (!exact)
    {
        ivec4 _3dpix = Average3DCapture(x3d, y3d, block, scale3D);
        if (only3D)
        {
            colA = _3dpix;
            alphaA = colA.a != 0;
        }
        else
        {
            colA = CompositePixel(val1, val2, val3, _3dpix, alphaA);
        }
        return;
    }
#endif

    ivec3 sum = ivec3(0);
    int set = 0;
    for (int j = 0; j < block.count.y; j++)
    {
        for (int i = 0; i < block.count.x; i++)
        {
            ivec4 sub = Fetch3DCaptureAt(x3d + i, y3d + j, scale3D);
            bool subAlpha = sub.a != 0;
            if (!only3D)
                sub = CompositePixel(val1, val2, val3, sub, subAlpha);
            if (u3DRatio.y == 1)
            {
                sum += sub.rgb;
                set += subAlpha ? 1 : 0;
            }
            else
            {
                int weight = BlockWeight(block, i, j);
                sum += sub.rgb * weight;
                set += subAlpha ? weight : 0;
            }
        }
    }

    int n = u3DRatio.x * u3DRatio.x;
    colA = ivec4((sum + n / 2) / n, 0);
    alphaA = set * 2 >= n;
}
#endif

uint TexelWord(uvec4 texel)
{
    return texel.r | (texel.g << 8) | (texel.b << 16) | (texel.a << 24);
}

void main()
{
    ivec2 frag = ivec2(gl_FragCoord.xy);
    int row = frag.y - uDstRow * uScale;    // hi-res row in the captured rectangle
    int line = row / uScale;                // the capture line
    int subrow = row - line * uScale;
    int x = frag.x / uScale;                // native column

    uint capcnt = TexelWord(texelFetch(PlanesTex, ivec2(768, line), 0));
    // The bit layout is in docs/code-notes.md.
    uint linectrl = TexelWord(texelFetch(PlanesTex, ivec2(769, line), 0));
    uint mode = (capcnt >> 29) & 0x3u;

    // source A: the 3D layer alone, or the composite of the 2D planes and the 3D
    ivec4 colA = ivec4(0);
    bool alphaA = false;
    if (mode != 1u)
    {
        int xscroll = int(linectrl & 0x1FFu);
        if (xscroll >= 256)
            xscroll -= 512;
#ifdef DOWN3D
        SourceADown3D(frag, row, x, line, capcnt, xscroll, colA, alphaA);
#else
        int x3d = frag.x + xscroll * uScale;

        if ((capcnt & (1u << 24)) != 0u)
        {
            colA = Fetch3DCapture(x3d, row);
            alphaA = colA.a != 0;
        }
        else
        {
            ivec4 val1 = ivec4(texelFetch(PlanesTex, ivec2(x, line), 0));
            ivec4 val2 = ivec4(texelFetch(PlanesTex, ivec2(x + 256, line), 0));
            ivec4 val3 = ivec4(texelFetch(PlanesTex, ivec2(x + 512, line), 0));

            ivec4 _3dpix = ivec4(0);
            if ((val3.a & 0xF) <= 4)
                _3dpix = Fetch3DCapture(x3d, row);

            colA = CompositePixel(val1, val2, val3, _3dpix, alphaA);
        }
#endif
    }

    // source B: the hi-res copy of the bank, or the native words upscaled
    bool hasB = (linectrl & (1u << 10)) != 0u;
    uint wordB = 0u;
    if (mode != 0u && hasB)
    {
        if ((linectrl & (1u << 9)) != 0u)
            wordB = texelFetch(BankBTex, ivec2(frag.x, int((linectrl >> 16) & 0xFFu) * uScale + subrow), 0).r;
        else
            wordB = texelFetch(SrcBTex, ivec2(x, line), 0).r;
    }

    uint rA = uint(colA.r >> 1) & 0x1Fu;
    uint gA = uint(colA.g >> 1) & 0x1Fu;
    uint bA = uint(colA.b >> 1) & 0x1Fu;
    uint aA = alphaA ? 1u : 0u;

    uint word;
    if (mode == 0u)
    {
        word = rA | (gA << 5) | (bA << 10) | (aA << 15);
    }
    else if (mode == 1u)
    {
        // zero without a source B, as DoCapture writes then
        word = wordB;
    }
    else
    {
        uint eva = min(capcnt & 0x1Fu, 16u);
        uint evb = min((capcnt >> 8) & 0x1Fu, 16u);

        if (hasB)
        {
            uint rB = wordB & 0x1Fu;
            uint gB = (wordB >> 5) & 0x1Fu;
            uint bB = (wordB >> 10) & 0x1Fu;
            uint aB = wordB >> 15;

            uint rD = min(((rA * aA * eva) + (rB * aB * evb) + 8u) >> 4, 0x1Fu);
            uint gD = min(((gA * aA * eva) + (gB * aB * evb) + 8u) >> 4, 0x1Fu);
            uint bD = min(((bA * aA * eva) + (bB * aB * evb) + 8u) >> 4, 0x1Fu);
            uint aD = (eva > 0u ? aA : 0u) | (evb > 0u ? aB : 0u);

            word = rD | (gD << 5) | (bD << 10) | (aD << 15);
        }
        else
        {
            // DoCapture's branch for a source B bank not in LCDC mode: no B term, alpha only from A.
            uint rD = ((rA * aA * eva) + 8u) >> 4;
            uint gD = ((gA * aA * eva) + 8u) >> 4;
            uint bD = ((bA * aA * eva) + 8u) >> 4;
            uint aD = eva > 0u ? aA : 0u;

            word = rD | (gD << 5) | (bD << 10) | (aD << 15);
        }
    }

    // Mask for Adreno 840: without it a word with bit 15 set saturates in the R16UI target and opaque came out white.
    oWord = uvec4(word & 0xFFFFu, 0u, 0u, 0u);
}
)";

// The target layout is in docs/code-notes.md.
const char* kFilter2DKeyFS = R"(#version 320 es

precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D ScreenTex;
uniform int uHiresCap;

layout(location = 0) out uvec4 oTexel;

void main()
{
    ivec2 pos = ivec2(gl_FragCoord.xy);
    uvec4 ctrl = texelFetch(ScreenTex, ivec2(256*3, pos.y), 0);
    uint dispmode = ctrl.b & 0x3u;

    uint key;
    if (dispmode >= 2u || (uHiresCap != 0 && (ctrl.r & 0x80u) != 0u))
    {
        key = 0x80000u | uint(pos.x) | (uint(pos.y) << 8);
    }
    else
    {
        // dispmode 0 only reads plane 0
        uvec4 color = texelFetch(ScreenTex, pos, 0);
        uint slot3D = 0u;
        if (dispmode == 1u && (texelFetch(ScreenTex, pos + ivec2(512, 0), 0).a & 0xFu) <= 4u)
        {
            color = texelFetch(ScreenTex, pos + ivec2(256, 0), 0);
            slot3D = 0x40000u;
        }

        key = (color.r & 0x3Fu) | ((color.g & 0x3Fu) << 6) | ((color.b & 0x3Fu) << 12) | slot3D;
    }

    oTexel = uvec4(uint(pos.x) | (uint(pos.y % 192) << 8), key, 0u, 0u);
}
)";

// MMPX
// by Morgan McGuire and Mara Gagiu
// https://casual-effects.com/research/McGuire2021PixelArt/
// License: MIT
//
// Copyright 2020 Morgan McGuire & Mara Gagiu
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.
//
// adapted for glsl by hunterk
//
// The rules are the same as MmpxPrePassShader's (ShaderProgramSource.kt), which only assigns a neighbor to J, K, L or M.
const char* kFilter2DMmpxFS = R"(#version 320 es

precision highp float;
precision highp int;
precision highp usampler2D;

uniform usampler2D SrcTex;
uniform int uSrcW;      // SrcTex's width, 256 or 512
uniform int uScreenH;   // the rows one screen has in SrcTex, half its height
uniform int uIdentity;  // write every sub-pixel's own native pixel (debug.melonade.filter2d 3)

layout(location = 0) out uvec4 oTexel;

ivec2 gFrag;    // this texel in the output
ivec2 gPos;     // this texel's pixel in SrcTex
int gRowMin;    // SrcTex's first row of this pixel's screen

// The source texel x, y texels away (y grows downwards), kept inside this pixel's screen; x is the native pixel, y the key.
uvec2 src(int x, int y)
{
    ivec2 pos = clamp(gPos + ivec2(x, y), ivec2(0, gRowMin), ivec2(uSrcW - 1, gRowMin + uScreenH - 1));
    return texelFetch(SrcTex, pos, 0).rg;
}

// BT.709 scaled to integers; a line that stays as it is never counts as darker, so the tip rules can't pick it.
int luma(uvec2 c)
{
    if ((c.y & 0x80000u) != 0u)
        return 0x7FFFFFFF;
    return int(c.y & 0x3Fu) * 2126 + int((c.y >> 6) & 0x3Fu) * 7152 + int((c.y >> 12) & 0x3Fu) * 722;
}

bool same(uvec2 B, uvec2 A0) { return B.y == A0.y; }
bool notsame(uvec2 B, uvec2 A0) { return B.y != A0.y; }
bool all_eq2(uvec2 B, uvec2 A0, uvec2 A1) { return same(B, A0) && same(B, A1); }
bool all_eq3(uvec2 B, uvec2 A0, uvec2 A1, uvec2 A2) { return same(B, A0) && same(B, A1) && same(B, A2); }
bool all_eq4(uvec2 B, uvec2 A0, uvec2 A1, uvec2 A2, uvec2 A3) { return same(B, A0) && same(B, A1) && same(B, A2) && same(B, A3); }
bool any_eq3(uvec2 B, uvec2 A0, uvec2 A1, uvec2 A2) { return same(B, A0) || same(B, A1) || same(B, A2); }
bool none_eq2(uvec2 B, uvec2 A0, uvec2 A1) { return notsame(B, A0) && notsame(B, A1); }
bool none_eq4(uvec2 B, uvec2 A0, uvec2 A1, uvec2 A2, uvec2 A3) { return notsame(B, A0) && notsame(B, A1) && notsame(B, A2) && notsame(B, A3); }

void writeTexel(uvec2 picked)
{
    uint coord = picked.x;
    if (uIdentity != 0)
    {
        ivec2 native = gFrag / (uSrcW / 128);
        coord = uint(native.x) | (uint(native.y % 192) << 8);
    }

    // the mask for the R16UI maps: see the Adreno note at the end of kHiresCaptureFS_Main
    oTexel = uvec4(coord & 0xFFFFu, picked.y, 0u, 0u);
}

void main()
{
    gFrag = ivec2(gl_FragCoord.xy);
    gPos = gFrag >> 1;
    gRowMin = gPos.y >= uScreenH ? uScreenH : 0;

    // Our current pixel
    uvec2 E = src(0, 0);

    // Input: A-I central 3x3 grid
    uvec2 A = src(-1, -1);
    uvec2 B = src(0, -1);
    uvec2 C = src(1, -1);

    uvec2 D = src(-1, 0);
    uvec2 F = src(1, 0);

    uvec2 G = src(-1, 1);
    uvec2 H = src(0, 1);
    uvec2 I = src(1, 1);

    // Default to nearest magnification
    uvec2 J = E;
    uvec2 K = E;
    uvec2 L = E;
    uvec2 M = E;

    // Skip constant 3x3 centers and just use nearest-neighbor them
    if (same(E, A) && same(E, B) && same(E, C) && same(E, D) && same(E, F) && same(E, G) && same(E, H) && same(E, I))
    {
        writeTexel(E);
        return;
    }

    // Read additional values at the tips of the diamond pattern
    uvec2 P = src(0, -2);
    uvec2 Q = src(-2, 0);
    uvec2 R = src(2, 0);
    uvec2 S = src(0, 2);

    // Precompute luminances
    int Bl = luma(B);
    int Dl = luma(D);
    int El = luma(E);
    int Fl = luma(F);
    int Hl = luma(H);

    // Round some corners and fill in 1:1 slopes, but preserve sharp right angles. In each expression the 1st clause is from EPX, the 2nd
    // avoids double diagonal filling on 1:1 slopes (luminance breaks the tie for thick features), the 3rd preserves square corners and the
    // 4th keeps 1-pixel bumps on straight lines that are darker than their background (like the tail of a pixel art 4)
    if (((same(D, B) && notsame(D, H) && notsame(D, F))) && ((El >= Dl) || same(E, A)) && any_eq3(E, A, C, G) && ((El < Dl) || notsame(A, D) || notsame(E, P) || notsame(E, Q))) J = D;
    if (((same(B, F) && notsame(B, D) && notsame(B, H))) && ((El >= Bl) || same(E, C)) && any_eq3(E, A, C, I) && ((El < Bl) || notsame(C, B) || notsame(E, P) || notsame(E, R))) K = B;
    if (((same(H, D) && notsame(H, F) && notsame(H, B))) && ((El >= Hl) || same(E, G)) && any_eq3(E, A, G, I) && ((El < Hl) || notsame(G, H) || notsame(E, S) || notsame(E, Q))) L = H;
    if (((same(F, H) && notsame(F, B) && notsame(F, D))) && ((El >= Fl) || same(E, I)) && any_eq3(E, C, G, I) && ((El < Fl) || notsame(I, H) || notsame(E, R) || notsame(E, S))) M = F;

    // Clean up disconnected line intersections. The 1st clause recognizes being on the inside of a diagonal corner, the 2nd makes sure
    // that it is not a notch at the edge of a checkerboard dithering pattern
    if ((notsame(E, F) && all_eq4(E, C, I, D, Q) && all_eq2(F, B, H)) && notsame(F, src(3, 0))) K = M = F;
    if ((notsame(E, D) && all_eq4(E, A, G, F, R) && all_eq2(D, B, H)) && notsame(D, src(-3, 0))) J = L = D;
    if ((notsame(E, H) && all_eq4(E, G, I, B, P) && all_eq2(H, D, F)) && notsame(H, src(0, 3))) L = M = H;
    if ((notsame(E, B) && all_eq4(E, A, C, H, S) && all_eq2(B, D, F)) && notsame(B, src(0, -3))) J = K = B;

    // Remove tips of bright triangles on dark backgrounds
    if ((Bl < El) && all_eq4(E, G, H, I, S) && none_eq4(E, A, D, C, F)) J = K = B;
    if ((Hl < El) && all_eq4(E, A, B, C, P) && none_eq4(E, D, G, I, F)) L = M = H;
    if ((Fl < El) && all_eq4(E, A, D, G, Q) && none_eq4(E, B, C, I, H)) K = M = F;
    if ((Dl < El) && all_eq4(E, C, F, I, R) && none_eq4(E, B, A, G, H)) J = L = D;

    // Further neighborhood peeking to identify 2:1 and 1:2 slopes of constant color. These extend a color assigned by the rules above
    // instead of drawing from the source image
    if (notsame(H, B))
    {
        // Above a 2:1 slope or -2:1 slope
        if (notsame(H, A) && notsame(H, E) && notsame(H, C))
        {
            if (all_eq3(H, G, F, R) && none_eq2(H, D, src(2, -1))) L = M;
            if (all_eq3(H, I, D, Q) && none_eq2(H, F, src(-2, -1))) M = L;
        }

        // Below a 2:1 or -2:1 slope (the above patterns reflected vertically)
        if (notsame(B, I) && notsame(B, G) && notsame(B, E))
        {
            if (all_eq3(B, A, F, R) && none_eq2(B, D, src(2, 1))) J = K;
            if (all_eq3(B, C, D, Q) && none_eq2(B, F, src(-2, 1))) K = J;
        }
    }

    if (notsame(F, D))
    {
        // Right of a -1:2 or 1:2 slope (the left patterns below reflected horizontally)
        if (notsame(D, I) && notsame(D, E) && notsame(D, C))
        {
            if (all_eq3(D, A, H, S) && none_eq2(D, B, src(1, 2))) J = L;
            if (all_eq3(D, G, B, P) && none_eq2(D, H, src(1, -2))) L = J;
        }

        // Left of a 1:2 or -1:2 slope (the 2:1 patterns above transposed)
        if (notsame(F, E) && notsame(F, A) && notsame(F, G))
        {
            if (all_eq3(F, C, H, S) && none_eq2(F, B, src(-1, 2))) K = M;
            if (all_eq3(F, I, B, P) && none_eq2(F, H, src(-1, -2))) M = K;
        }
    }

    // Determine which of our 4 output pixels we need to use
    bool left = (gFrag.x & 1) == 0;
    bool top = (gFrag.y & 1) == 0;
    writeTexel(left ? (top ? J : L) : (top ? K : M));
}
)";



// GPU 2D shadow programs' shared source: MemTex (R32UI, 256 words a row) holds the flats and palettes; every field taken is masked.
const char* kShadow2DMemFS = R"(
uniform highp usampler2D MemTex;

const int MemABG = 0;
const int MemBBG = 512;
const int MemAOBJ = 640;
const int MemBOBJ = 896;
const int MemABGExt = 1024;
const int MemBBGExt = 1056;
const int MemAOBJExt = 1088;
const int MemBOBJExt = 1096;
const int MemPal = 1104;

uint MemWord(int base, int addr)
{
    return texelFetch(MemTex, ivec2((addr >> 2) & 255, base + (addr >> 10)), 0).r;
}

uint MemByte(int base, int addr)
{
    return (MemWord(base, addr) >> uint((addr & 3) * 8)) & 0xFFu;
}

uint MemHalf(int base, int addr)
{
    return (MemWord(base, addr) >> uint((addr & 2) * 8)) & 0xFFFFu;
}

// SoftRenderer::DrawPixel_Accel's plane word for a 15-bit color: green's low bit is the color's bit 15
uint ColorWord(uint color, uint flag)
{
    uint r = (color & 0x1Fu) << 1;
    uint g = ((color & 0x3E0u) >> 4) | ((color & 0x8000u) >> 15);
    uint b = (color & 0x7C00u) >> 9;
    return r | (g << 8) | (b << 16) | flag;
}
)";

// The OBJ pass: one quad per sprite instance into ObjTex at native resolution; lowest (priority, OAM index) wins.
const char* kShadow2DObjVS = R"(#version 320 es

precision highp float;
precision highp int;

in ivec4 iGeom;     // X, the first line's ObjTex row, width, lines
in uvec4 iSprite;   // the sprite's row on the first line, attributes 0-2
in uvec4 iMisc;     // OAM index, DISPCNT, flags (unit B, OBJ window), height

uniform int uObjW;
uniform int uWideOffset;

flat out ivec4 vGeom;
flat out uvec4 vSprite;
flat out uvec4 vMisc;

void main()
{
    int x = iGeom.x + uWideOffset + ((gl_VertexID & 1) != 0 ? iGeom.z : 0);
    int y = iGeom.y + ((gl_VertexID & 2) != 0 ? iGeom.w : 0);
    uint key = ((iSprite.w >> 10) & 0x3u) * 128u + (iMisc.x & 0x7Fu);
    float depth = (float(key) + 0.5) / 512.0;
    gl_Position = vec4(float(x) / float(uObjW) * 2.0 - 1.0, float(y) / 768.0 * 2.0 - 1.0, depth * 2.0 - 1.0, 1.0);
    vGeom = iGeom;
    vSprite = iSprite;
    vMisc = iMisc;
}
)";

const char* kShadow2DObjFS_Head = R"(#version 320 es

precision highp float;
precision highp int;
precision highp usampler2D;

uniform int uWideOffset;

flat in ivec4 vGeom;
flat in uvec4 vSprite;
flat in uvec4 vMisc;

layout(location = 0) out uvec4 oObj;
)";

// SoftRenderer::DrawSprite_Normal for one pixel: R gets the OBJLine word, an OBJ window sprite sets G; transparent draws nothing.
const char* kShadow2DObjFS_Main = R"(
void main()
{
    ivec2 frag = ivec2(gl_FragCoord.xy);
    int width = vGeom.z;
    int xoff = frag.x - uWideOffset - vGeom.x;
    if (xoff < 0 || xoff >= width)
        discard;

    int height = int(vMisc.w);
    int ypos = int(vSprite.x) + (frag.y - vGeom.y);
    uint attr0 = vSprite.y & 0xFFFFu;
    uint attr1 = vSprite.z & 0xFFFFu;
    uint attr2 = vSprite.w & 0xFFFFu;
    uint dispcnt = vMisc.y;
    bool unitB = (vMisc.z & 1u) != 0u;
    bool window = (vMisc.z & 2u) != 0u;
    int base = unitB ? MemBOBJ : MemAOBJ;
    int mask = unitB ? 0x1FFFF : 0x3FFFF;

    // the flips, as the CPU's stepping works out to
    if ((attr1 & 0x2000u) != 0u)
        ypos = height - 1 - ypos;
    int x = (attr1 & 0x1000u) != 0u ? width - 1 - xoff : xoff;

    uint pixelattr = ((attr2 & 0x0C00u) << 6) | 0xC0000u;
    uint tilenum = attr2 & 0x03FFu;
    uint mode = window ? 0u : ((attr0 >> 10) & 0x3u);
    uint pixel;

    if (mode == 3u)
    {
        // bitmap sprite. alpha 0 and the reserved mapping never become instances
        uint alpha = (attr2 >> 12) & 0xFu;
        pixelattr |= 0xC0000000u | ((alpha + 1u) << 24);

        int addr;
        if ((dispcnt & 0x40u) != 0u)
            addr = int(tilenum << (7u + ((dispcnt >> 22) & 0x1u))) + ypos * width * 2;
        else if ((dispcnt & 0x20u) != 0u)
            addr = int(((tilenum & 0x01Fu) << 4) + ((tilenum & 0x3E0u) << 7)) + ypos * 256 * 2;
        else
            addr = int(((tilenum & 0x00Fu) << 4) + ((tilenum & 0x3F0u) << 7)) + ypos * 128 * 2;
        addr += x * 2;

        uint color = MemHalf(base, addr & mask);
        if ((color & 0x8000u) == 0u)
            discard;
        pixel = color | pixelattr;
    }
    else
    {
        bool color256 = (attr0 & 0x2000u) != 0u;
        int tile = int(tilenum);
        if ((dispcnt & 0x10u) != 0u)
        {
            tile <<= int((dispcnt >> 20) & 0x3u);
            tile += ((ypos >> 3) * (width >> 3)) << (color256 ? 1 : 0);
        }
        else
            tile += (ypos >> 3) * 0x20;

        pixelattr |= (mode == 1u) ? 0x80000000u : 0x10000000u;

        uint color;
        if (color256)
        {
            int addr = (tile << 5) + ((ypos & 0x7) << 3) + ((x >> 3) << 6) + (x & 0x7);
            color = MemByte(base, addr & mask);
            if ((dispcnt & 0x80000000u) == 0u)
                pixelattr |= 0x1000u;
            else
                pixelattr |= (attr2 & 0xF000u) >> 4;
        }
        else
        {
            int addr = (tile << 5) + ((ypos & 0x7) << 2) + ((x >> 3) << 5) + ((x & 0x7) >> 1);
            uint twoPixels = MemByte(base, addr & mask);
            color = (x & 1) != 0 ? (twoPixels >> 4) : (twoPixels & 0xFu);
            pixelattr |= 0x1000u | ((attr2 & 0xF000u) >> 8);
        }

        if (color == 0u)
            discard;
        pixel = color | pixelattr;
    }

    oObj = window ? uvec4(0u, 1u, 0u, 0u) : uvec4(pixel, 0u, 0u, 0u);
}
)";

const char* kShadow2DVS = R"(#version 320 es

in vec2 vPosition;

void main()
{
    gl_Position = vec4(vPosition, 0.0, 1.0);
}
)";

const char* kShadow2DFS_Main = R"(
// Each line's state block (GPU2D::ShadowStateWords words as Shadow2D::W_*), 8 texels a line; word 0 bit 31 is the drawn bit.
uniform highp usampler2D LineStateTex;
// the OBJ pass's output: R the OBJ line pixel, G the OBJ window
uniform highp usampler2D ObjTex;
// the columns ObjTex has left of X 0
uniform int uObjOffset;
// the planes pass's output: planes 0-2, and in A whether a 2D layer drew the pixel
uniform highp usampler2D PlanesTex;

#ifdef WIDE
#define SHADOW_OFFSET uWideOffset
#else
#define SHADOW_OFFSET 0
#endif

// SoftRenderer::DrawBG_Text for one pixel at native X nx (carries on through the tilemap past the edges); 0 is transparent.
uint TextBGPixel(int bg, int nx, int vcount, bool unitB, uint dispcnt, uint bgcnt, uint pos)
{
    int xoff = (int(pos & 0xFFFFu) + nx) & 0x1FF;
    int yoff = (int((pos >> 16) & 0xFFFFu) + vcount) & 0x1FF;
    int widexmask = (bgcnt & 0x4000u) != 0u ? 0x100 : 0;

    int tileset, tilemap, mask, base;
    if (unitB)
    {
        tileset = int((bgcnt & 0x003Cu) << 12);
        tilemap = int((bgcnt & 0x1F00u) << 3);
        mask = 0x1FFFF;
        base = MemBBG;
    }
    else
    {
        tileset = int(((dispcnt & 0x07000000u) >> 8) + ((bgcnt & 0x003Cu) << 12));
        tilemap = int(((dispcnt & 0x38000000u) >> 11) + ((bgcnt & 0x1F00u) << 3));
        mask = 0x7FFFF;
        base = MemABG;
    }

    if ((bgcnt & 0x8000u) != 0u)
    {
        tilemap += (yoff & 0x1F8) << 3;
        if ((bgcnt & 0x4000u) != 0u)
            tilemap += (yoff & 0x100) << 3;
    }
    else
        tilemap += (yoff & 0xF8) << 3;

    int tile = int(MemHalf(base, (tilemap + ((xoff & 0xF8) >> 2) + ((xoff & widexmask) << 3)) & mask));
    int ty = (tile & 0x0800) != 0 ? 7 - (yoff & 0x7) : (yoff & 0x7);
    int tx = (tile & 0x0400) != 0 ? 7 - (xoff & 0x7) : (xoff & 0x7);
    int palBase = unitB ? 0x400 : 0;

    uint color;
    if ((bgcnt & 0x0080u) != 0u)
    {
        int pixels = tileset + ((tile & 0x03FF) << 6) + (ty << 3);
        int c = int(MemByte(base, (pixels + tx) & mask));
        if (c == 0)
            return 0u;
        if ((dispcnt & 0x40000000u) != 0u)
        {
            int slot = (bg < 2 && (bgcnt & 0x2000u) != 0u) ? (2 + bg) : bg;
            color = MemHalf(unitB ? MemBBGExt : MemABGExt, slot * 8192 + ((tile >> 12) & 0xF) * 512 + c * 2);
        }
        else
            color = MemHalf(MemPal, palBase + c * 2);
    }
    else
    {
        int pixels = tileset + ((tile & 0x03FF) << 5) + (ty << 2);
        int b = int(MemByte(base, (pixels + (tx >> 1)) & mask));
        int c = (tx & 0x1) != 0 ? (b >> 4) : (b & 0xF);
        if (c == 0)
            return 0u;
        color = MemHalf(MemPal, palBase + ((((tile & 0xF000) >> 8) + c) * 2));
    }

    return ColorWord(color, 0x01000000u << uint(bg));
}

// SoftRenderer::DrawBG_Affine or DrawBG_Extended's tiled mode for BG2 or BG3 at x, y in 1/256 pixels; 0 is transparent.
uint RotBGPixel(int bg, int x, int y, bool ext, bool unitB, uint dispcnt, uint bgcnt)
{
    // The tile bits of a 128 to 1024 pixel BG; without wrap (BGCNT bit 13) anything past its edges is transparent.
    int size = int((bgcnt >> 14) & 0x3u);
    int coordmask = (0x8000 << size) - 0x800;
    if ((bgcnt & 0x2000u) == 0u && ((x | y) & ~(coordmask | 0x7FF)) != 0)
        return 0u;

    int tileset, tilemap, mask, base;
    if (unitB)
    {
        tileset = int((bgcnt & 0x003Cu) << 12);
        tilemap = int((bgcnt & 0x1F00u) << 3);
        mask = 0x1FFFF;
        base = MemBBG;
    }
    else
    {
        tileset = int(((dispcnt & 0x07000000u) >> 8) + ((bgcnt & 0x003Cu) << 12));
        tilemap = int(((dispcnt & 0x38000000u) >> 11) + ((bgcnt & 0x1F00u) << 3));
        mask = 0x7FFFF;
        base = MemABG;
    }

    int map = (((y & coordmask) >> 11) << (4 + size)) + ((x & coordmask) >> 11);
    int tx = (x >> 8) & 0x7;
    int ty = (y >> 8) & 0x7;
    int palBase = unitB ? 0x400 : 0;

    uint color;
    if (ext)
    {
        // a 16-bit tilemap: flips, and the extended palette slot is the BG's own
        int tile = int(MemHalf(base, (tilemap + (map << 1)) & mask));
        if ((tile & 0x0400) != 0)
            tx = 7 - tx;
        if ((tile & 0x0800) != 0)
            ty = 7 - ty;
        int c = int(MemByte(base, (tileset + ((tile & 0x03FF) << 6) + (ty << 3) + tx) & mask));
        if (c == 0)
            return 0u;
        if ((dispcnt & 0x40000000u) != 0u)
            color = MemHalf(unitB ? MemBBGExt : MemABGExt, bg * 8192 + ((tile >> 12) & 0xF) * 512 + c * 2);
        else
            color = MemHalf(MemPal, palBase + c * 2);
    }
    else
    {
        // an 8-bit tilemap of 256-color tiles
        int tile = int(MemByte(base, (tilemap + map) & mask));
        int c = int(MemByte(base, (tileset + (tile << 6) + (ty << 3) + tx) & mask));
        if (c == 0)
            return 0u;
        color = MemHalf(MemPal, palBase + c * 2);
    }

    return ColorWord(color, 0x01000000u << uint(bg));
}

// SoftRenderer::InterleaveSprites's color for an opaque OBJ line pixel, with the BG pass's DISPCNT
uint SpritePixel(uint obj, bool unitB, uint dispcnt)
{
    uint color;
    if ((obj & 0x8000u) != 0u)
        color = obj & 0x7FFFu;
    else if ((dispcnt & 0x80000000u) != 0u && (obj & 0x1000u) == 0u)
        color = MemHalf(unitB ? MemBOBJExt : MemAOBJExt, int(obj & 0xFFFu) * 2);
    else
        color = MemHalf(MemPal, (unitB ? 0x600 : 0x200) + int(obj & 0xFFu) * 2);
    return ColorWord(color, obj & 0xFF000000u);
}

// a layer past the edge: only in its wide mode 1, within the BG's extents
bool WideBG(int bg, int nx, uint modes, uint left, uint right)
{
    if (((modes >> uint(bg * 2)) & 0x3u) != 1u)
        return false;
    if (nx < 0)
        return -nx <= int((left >> uint(bg * 8)) & 0xFFu);
    return nx - 255 <= int((right >> uint(bg * 8)) & 0xFFu);
}

// The screen column a Wide_Repeat wing pixel repeats: the last two columns alternate, so a dithered row keeps its pattern.
int RepeatColumn(int nx)
{
    return nx < 0 ? (nx & 1) : 254 + (nx & 1);
}

// a stack entry from a 2D layer (a BG or a sprite), not the backdrop, the 3D layer or nothing
bool Is2D(uint word)
{
    return ((word >> 24) & 0x9Fu) != 0u;
}

ivec4 PlaneBytes(uint word)
{
    return ivec4(int(word & 0xFFu), int((word >> 8) & 0xFFu), int((word >> 16) & 0xFFu), int((word >> 24) & 0xFFu));
}

// SoftRenderer's ColorBlend4/5 and brightness up/down on plane words, with the same packed u32 maths, so EVA/EVB/EVY match the CPU.
uint ColorBlend4(uint val1, uint val2, uint eva, uint evb)
{
    uint r =  (((val1 & 0x00003Fu) * eva) + ((val2 & 0x00003Fu) * evb) + 0x000008u) >> 4;
    uint g = ((((val1 & 0x003F00u) * eva) + ((val2 & 0x003F00u) * evb) + 0x000800u) >> 4) & 0x007F00u;
    uint b = ((((val1 & 0x3F0000u) * eva) + ((val2 & 0x3F0000u) * evb) + 0x080000u) >> 4) & 0x7F0000u;
    r = min(r, 0x00003Fu);
    g = min(g, 0x003F00u);
    b = min(b, 0x3F0000u);
    return r | g | b | 0xFF000000u;
}

uint ColorBlend5(uint val1, uint val2)
{
    uint eva = ((val1 >> 24) & 0x1Fu) + 1u;
    uint evb = 32u - eva;
    if (eva == 32u)
        return val1;

    uint r =  (((val1 & 0x00003Fu) * eva) + ((val2 & 0x00003Fu) * evb) + 0x000010u) >> 5;
    uint g = ((((val1 & 0x003F00u) * eva) + ((val2 & 0x003F00u) * evb) + 0x001000u) >> 5) & 0x007F00u;
    uint b = ((((val1 & 0x3F0000u) * eva) + ((val2 & 0x3F0000u) * evb) + 0x100000u) >> 5) & 0x7F0000u;
    r = min(r, 0x00003Fu);
    g = min(g, 0x003F00u);
    b = min(b, 0x3F0000u);
    return r | g | b | 0xFF000000u;
}

uint ColorBrightnessUp(uint val, uint factor, uint bias)
{
    uint rb = val & 0x3F003Fu;
    uint g = val & 0x003F00u;
    rb += ((((0x3F003Fu - rb) * factor) + (bias * 0x010001u)) >> 4) & 0x3F003Fu;
    g +=  ((((0x003F00u - g ) * factor) + (bias * 0x000100u)) >> 4) & 0x003F00u;
    return rb | g | 0xFF000000u;
}

uint ColorBrightnessDown(uint val, uint factor, uint bias)
{
    uint rb = val & 0x3F003Fu;
    uint g = val & 0x003F00u;
    rb -= (((rb * factor) + (bias * 0x010001u)) >> 4) & 0x3F003Fu;
    g -=  (((g  * factor) + (bias * 0x000100u)) >> 4) & 0x003F00u;
    return rb | g | 0xFF000000u;
}

// The 2nd target bit a stack entry's flag byte stands for in BLDCNT: sprites 0x1000, 3D 0x0100, others their bit << 8.
uint BlendTarget2(uint flag)
{
    if ((flag & 0x80u) != 0u) return 0x1000u;
    if ((flag & 0x40u) != 0u) return 0x0100u;
    return flag << 8;
}

// SoftRenderer::ColorComposite; win's bit 0x20 enables the BLDCNT effect at the pixel.
uint ColorComposite(uint val1, uint val2, uint blend, uint evy, uint win)
{
    uint coloreffect = 0u;
    uint eva = 0u, evb = 0u;
    uint flag1 = val1 >> 24;
    uint flag2 = val2 >> 24;
    uint blendCnt = blend & 0xFFFFu;
    uint target2 = BlendTarget2(flag2);

    if ((flag1 & 0x80u) != 0u && (blendCnt & target2) != 0u)
    {
        // sprite blending: semi-transparent sprites, and bitmap sprites with their own alpha
        coloreffect = 1u;
        if ((flag1 & 0x40u) != 0u)
        {
            eva = flag1 & 0x1Fu;
            evb = 16u - eva;
        }
        else
        {
            eva = (blend >> 16) & 0xFFu;
            evb = (blend >> 24) & 0xFFu;
        }
    }
    else if ((flag1 & 0x40u) != 0u && (blendCnt & target2) != 0u)
    {
        // 3D layer blending
        coloreffect = 4u;
    }
    else
    {
        if      ((flag1 & 0x80u) != 0u) flag1 = 0x10u;
        else if ((flag1 & 0x40u) != 0u) flag1 = 0x01u;

        if ((blendCnt & flag1) != 0u && (win & 0x20u) != 0u)
        {
            coloreffect = (blendCnt >> 6) & 0x3u;
            if (coloreffect == 1u)
            {
                if ((blendCnt & target2) != 0u)
                {
                    eva = (blend >> 16) & 0xFFu;
                    evb = (blend >> 24) & 0xFFu;
                }
                else
                    coloreffect = 0u;
            }
        }
    }

    if (coloreffect == 1u) return ColorBlend4(val1, val2, eva, evb);
    if (coloreffect == 2u) return ColorBrightnessUp(val1, evy, 0x8u);
    if (coloreffect == 3u) return ColorBrightnessDown(val1, evy, 0x7u);
    if (coloreffect == 4u) return ColorBlend5(val1, val2);
    return val1;
}

// DrawScanline_BGOBJ's accelerated planes from a pixel's stack (top, second, third); unit B is ColorComposite with planes 1 and 2 cleared.
uvec3 StackPlanes(uint top, uint second, uint third, bool unitB, uint blend, uint blendEVY, uint win)
{
    uint blendCnt = blend & 0xFFFFu;
    uint eva = (blend >> 16) & 0xFFu;
    uint evb = (blend >> 24) & 0xFFu;
    uint flag1 = top >> 24;
    uint flag2 = second >> 24;
    if (!unitB && (flag1 & 0xC0u) == 0x40u && (blendCnt & BlendTarget2(flag2)) != 0u)
    {
        // 3D on top, blending
        return uvec3(second, ColorComposite(second, third, blend, blendEVY, win), 0x04000000u);
    }
    if (!unitB && (flag1 & 0xC0u) == 0x40u)
    {
        // 3D on top, normal or fade
        uint effect = (blendCnt >> 6) & 0x3u;
        if (effect == 1u || (blendCnt & 0x0001u) == 0u || (win & 0x20u) == 0u)
            effect = 0u;
        return uvec3(second, ColorComposite(second, third, blend, blendEVY, win), (effect << 24) | (blendEVY << 8));
    }
    if (!unitB && (flag2 & 0xC0u) == 0x40u && (blendCnt & 0x01C0u) == 0x0140u)
    {
        // 3D on bottom, blending: the CPU works out the sprite's EVA and EVB here but keeps only the effect.
        uint effect = 1u;
        uint target1;
        if      ((flag1 & 0x80u) != 0u) target1 = 0x0010u;
        else if ((flag1 & 0x40u) != 0u) target1 = 0x0001u;
        else                            target1 = flag1;
        if ((flag1 & 0xC0u) != 0xC0u && !(((blendCnt & target1) != 0u && (win & 0x20u) != 0u) || (flag1 & 0xC0u) == 0x80u))
            effect = 7u;
        return uvec3(top, ColorComposite(top, third, blend, blendEVY, win), (effect << 24) | (evb << 16) | (eva << 8));
    }
    // no potential 3D pixel involved (unit B always)
    return uvec3(ColorComposite(top, second, blend, blendEVY, win), 0u, 0x07000000u);
}

// UnitState::CalculateWindowMask's scan of one window up to column x in closed form; x2 is checked first, so x1 == x2 only closes.
bool InsideWindow(int x, uint coords, uint winState)
{
    int x1 = int(coords & 0xFFu);
    int x2 = int((coords >> 8) & 0xFFu);
    bool open = (winState & 0x2u) != 0u;
    bool opened = x1 <= x && x1 != x2;
    bool closed = x2 <= x;
    if (opened && closed)
        open = x1 > x2;
    else if (opened)
        open = true;
    else if (closed)
        open = false;
    return open && (winState & 0x1u) != 0u;
}

// CalculateWindowMask's WindowMask[x]: WINOUT, then the OBJ window, then window 1, then window 0.
uint WindowMask(int x, uint dispcnt, uint win0, uint win1, uint winCnt, uint winState, bool objWin)
{
    uint mask = (winCnt >> 16) & 0xFFu;
    if ((dispcnt & 0x8000u) != 0u && objWin)
        mask = (winCnt >> 24) & 0xFFu;
    if ((dispcnt & 0x4000u) != 0u && InsideWindow(x, win1, (winState >> 16) & 0xFFFFu))
        mask = (winCnt >> 8) & 0xFFu;
    if ((dispcnt & 0x2000u) != 0u && InsideWindow(x, win0, winState & 0xFFFFu))
        mask = winCnt & 0xFFu;
    return mask;
}

// A word's bits as a signed int, and a halfword sign-extended, by arithmetic.
int AsInt(uint w)
{
    return (w & 0x80000000u) != 0u ? -int(~w) - 1 : int(w);
}

int S16(uint w)
{
    int v = int(w & 0xFFFFu);
    return v >= 0x8000 ? v - 0x10000 : v;
}

#ifdef SHADOW2D_PLANES
// DrawPixel_Accel's 3-entry stack, top first (pushes past the third only count), and the same without the BGs sampled per sub-pixel.
#define PUSH(v) { if (found == 0) top = (v); else if (found == 1) second = (v); else if (found == 2) third = (v); found++; }
#define PUSH_NA(v) { if (foundNA == 0) na0 = (v); else if (foundNA == 1) na1 = (v); else if (foundNA == 2) na2 = (v); foundNA++; }

void main()
{
    // One native pixel: PlanesTex rows are the lines with no gap; columns start SHADOW_OFFSET left of X 0, so native X is signed.
    highp ivec2 frag = ivec2(gl_FragCoord.xy);
    int row = frag.y;
    int line = row >= 192 ? row - 192 : row;
    int nx = frag.x - SHADOW_OFFSET;

    uvec4 s0 = texelFetch(LineStateTex, ivec2(0, row), 0);  // flags, frame, DISPCNT, BGCNT 0-1
    uint flags = s0.x;
    if ((flags & 0x80000000u) == 0u)
        discard;
    uvec4 s1 = texelFetch(LineStateTex, ivec2(1, row), 0);  // BGCNT 2-3, BG0-2 scroll
    uvec4 s2 = texelFetch(LineStateTex, ivec2(2, row), 0);  // BG3 scroll, BG2 reference point, BG3's X
    uvec4 s5 = texelFetch(LineStateTex, ivec2(5, row), 0);  // window X/Y state, mosaic, BLDCNT with EVA and EVB
    uvec4 s6 = texelFetch(LineStateTex, ivec2(6, row), 0);  // EVY and backdrop, lines, wide modes, left extents
    uvec4 s7 = texelFetch(LineStateTex, ivec2(7, row), 0);  // right extents

    bool unitB = (flags & 0x1u) != 0u;
    uint dispcnt = s0.z;
    uint bgcnt[4] = uint[4](s0.w & 0xFFFFu, (s0.w >> 16) & 0xFFFFu, s1.x & 0xFFFFu, (s1.x >> 16) & 0xFFFFu);
    uint pos[4] = uint[4](s1.y, s1.z, s1.w, s2.x);
    int vcount = int(s6.y & 0xFFFFu);
    uint textMask = (flags >> 12) & 0xFu;
    bool bg0Is3D = (flags & 0x800u) != 0u;
    bool wing = nx < 0 || nx > 255;

    // Shadow2D::Wide_Repeat: a BG pixel at the edge column makes the wing repeat the last two columns, so work this pixel out as theirs.
    bool repeat = false;
    if (wing && (s6.z & 0xAAu) != 0u)
    {
        int ex = nx < 0 ? 0 : 255;
        for (int bg = 1; bg < 4; bg++)
        {
            if (((s6.z >> uint(bg * 2)) & 0x3u) == 2u && (textMask & (1u << uint(bg))) != 0u
                && TextBGPixel(bg, ex, vcount, unitB, dispcnt, bgcnt[bg], pos[bg]) != 0u)
                repeat = true;
        }
        if (repeat)
        {
            nx = RepeatColumn(nx);
            wing = false;
        }
    }

    // BG2 and BG3 as rotation/scaling BGs, and those the composite samples at sub-pixels, as BG bits.
    uint affineMask = ((flags >> 25) & 0x3u) << 2;
    uint rotMask = affineMask | (((flags >> 27) & 0x3u) << 2);
    uint hiresMask = ((flags >> 18) & 0x3u) << 2;
    uvec4 s3 = uvec4(0u), s4 = uvec4(0u);
    if (rotMask != 0u || (dispcnt & 0xE000u) != 0u)
    {
        s3 = texelFetch(LineStateTex, ivec2(3, row), 0);    // BG3's Y, BG2 rotation A-B, C-D, BG3 A-B
        s4 = texelFetch(LineStateTex, ivec2(4, row), 0);    // BG3 rotation C-D, window 0-1 coords, WINCNT
    }

    // The line's OBJ pixel if the BG pass shows sprites; past the edge only in sprite wide mode 1, or 3 for a sprite behind the 3D.
    uint obj = 0u;
    uint objWide = (s6.z >> 8) & 0x3u;
    if ((flags & (0x10u << 3)) != 0u && (!wing || objWide == 1u || objWide == 3u))
    {
        int ox = nx + uObjOffset;
        if (ox >= 0 && ox < textureSize(ObjTex, 0).x)
            obj = texelFetch(ObjTex, ivec2(ox, (unitB ? 192 : 0) + line), 0).r;
        if ((obj & 0x40000u) == 0u)
            obj = 0u;
        if (wing && objWide == 3u && (!bg0Is3D || ((obj >> 16) & 0x3u) <= (bgcnt[0] & 0x3u)))
            obj = 0u;
    }

    // The pixel's window mask (bits 0-3 BGs, 4 sprites, 5 BLDCNT effect); past the edges it's the edge column's.
    uint win = 0xFFu;
    if ((dispcnt & 0xE000u) != 0u)
    {
        int wx = clamp(nx, 0, 255);
        if ((flags & (1u << 17)) != 0u)
            wx = clamp(wx, 1, 254);
        bool objWin = false;
        if ((dispcnt & 0x8000u) != 0u)
            objWin = texelFetch(ObjTex, ivec2(wx + uObjOffset, 384 + (unitB ? 192 : 0) + line), 0).g != 0u;
        win = WindowMask(wx, dispcnt, s4.y, s4.z, s4.w, s5.x, objWin);
    }

    // DrawScanlineBGMode's order backwards: the first three opaque layers are DrawPixel_Accel's stack; the 3D layer is a placeholder.
    uint top = 0u, second = 0u, third = 0u;
    int found = 0;
    uint na0 = 0u, na1 = 0u, na2 = 0u;
    int foundNA = 0;
    int at2 = 3, at3 = 3;
    for (int prio = 0; prio < 4 && (found < 3 || foundNA < 3); prio++)
    {
        if (obj != 0u && int((obj >> 16) & 0x3u) == prio && (win & 0x10u) != 0u)
        {
            uint pixel = SpritePixel(obj, unitB, dispcnt);
            PUSH(pixel)
            PUSH_NA(pixel)
        }
        for (int bg = 0; bg < 4 && (found < 3 || foundNA < 3); bg++)
        {
            if (int(bgcnt[bg] & 0x3u) != prio || ((win >> uint(bg)) & 0x1u) == 0u)
                continue;
            if (bg == 0 && bg0Is3D)
            {
                PUSH(0x40000000u)
                PUSH_NA(0x40000000u)
                continue;
            }
            uint bit = 1u << uint(bg);
            if ((textMask & bit) == 0u && (rotMask & bit) == 0u)
                continue;
            if (wing && !WideBG(bg, nx, s6.z, s6.w, s7.x))
                continue;
            bool hires = (hiresMask & bit) != 0u;
            if (hires)
            {
                if (bg == 2)
                    at2 = min(foundNA, 3);
                else
                    at3 = min(foundNA, 3);
                if (found >= 3)
                    continue;
            }

            uint pixel;
            if ((textMask & bit) != 0u)
                pixel = TextBGPixel(bg, nx, vcount, unitB, dispcnt, bgcnt[bg], pos[bg]);
            else if (bg == 2)
                pixel = RotBGPixel(2, AsInt(s2.y) + nx * S16(s3.y), AsInt(s2.z) + nx * S16(s3.z),
                                   (affineMask & bit) == 0u, unitB, dispcnt, bgcnt[2]);
            else
                pixel = RotBGPixel(3, AsInt(s2.w) + nx * S16(s3.w), AsInt(s3.x) + nx * S16(s4.x),
                                   (affineMask & bit) == 0u, unitB, dispcnt, bgcnt[3]);
            if (pixel != 0u)
            {
                PUSH(pixel)
                if (!hires)
                    PUSH_NA(pixel)
            }
        }
    }
    uint backdrop = ColorWord((s6.x >> 16) & 0xFFFFu, 0x20000000u);
    PUSH(backdrop)
    PUSH_NA(backdrop)
    PUSH(0u)
    PUSH_NA(0u)

    uvec3 planes = StackPlanes(top, second, third, unitB, s5.w, s6.x & 0xFFu, win);
    oPlanes = uvec4(planes, ((Is2D(top) || Is2D(second) || Is2D(third)) ? 1u : 0u) | (repeat ? 2u : 0u));
    oStack = uvec4(na0, na1, na2, win | (uint(at2) << 8) | (uint(at3) << 10) | (repeat ? 0x1000u : 0u));
}
#else
// The composite's output pixel: its PlanesTex row, signed native X (wings are negative or past 255), and its sub-pixel in that pixel.
void OutputPixel(out int row, out int nx, out ivec2 sub)
{
    highp ivec2 frag = ivec2(gl_FragCoord.xy);
    int scale = int(u3DScale);
    // The output has 2 padding lines between the screens and the top screen starts WIDE_TOP rows down; margins are never drawn here.
    int screen = frag.y >= (194 + 2 * WIDE_MARGIN) * scale ? 1 : 0;
    int subY = frag.y - (screen != 0 ? 194 + 2 * WIDE_MARGIN : WIDE_TOP) * scale;
    row = screen * 192 + subY / scale;

    int subX = frag.x - SHADOW_OFFSET * scale;
    nx = subX >= 0 ? subX / scale : -((scale - 1 - subX) / scale);
    sub = ivec2(subX - nx * scale, subY - (subY / scale) * scale);
    fTexcoord = vec2((float(frag.x) + 0.5) / float(scale) - float(SHADOW_OFFSET),
                     float(screen * 192) + (float(subY) + 0.5) / float(scale));
}

#ifdef WIDE
// the field edge carry on a row whose middle this draws: a carried wing pixel shows its edge column's (RepeatColumn) at the same sub-pixel
bool CarriedWing(int row, int nx)
{
    if (nx >= 0 && nx <= 255)
        return false;
    int flags = int(texelFetch(ScreenTex, ivec2(256*3, row), 0).b);
    return (flags & CarryBit(nx < 0)) != 0;
}

// a wing pixel with no 2D layer of its own is the compositor's, edge checks and all
vec4 ShadowWingColor()
{
    ivec4 wingPixel = WingPixel(int(fTexcoord.y), WingSide(-1));
    wingPixel.rgb <<= 2;
    wingPixel.rgb |= (wingPixel.rgb >> 6);
    return vec4(vec3(wingPixel.bgr) / 255.0, 1.0);
}
#endif

// the rest is the compositor's main(), for a display mode 1 line, on the pixel's planes
vec4 ShadowColor(uint p0, uint p1, uint p2, int row)
{
    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, row), 0));
    float _3dxpos = float(mbright.a - ((mbright.b & 0x80) * 2));
    ivec4 val1 = PlaneBytes(p0);
    ivec4 val2 = PlaneBytes(p1);
    ivec4 val3 = PlaneBytes(p2);

    ivec4 _3dpix = ivec4(0);
    if ((val3.a & 0xF) <= 4)
        _3dpix = Fetch3D(fTexcoord.x + _3dxpos, ROW3D);

    bool opaque;
    ivec4 pixel = CompositePixel(val1, val2, val3, _3dpix, opaque);

    int brightmode = mbright.g >> 6;
    int evy = min(mbright.r & 0x1F, 16);
    if (brightmode == 1)
        pixel += ((0x3F - pixel) * evy) >> 4;
    else if (brightmode == 2)
        pixel -= ((pixel * evy) + 0xF) >> 4;

    pixel.rgb <<= 2;
    pixel.rgb |= (pixel.rgb >> 6);
    return vec4(vec3(pixel.bgr) / 255.0, 1.0);
}

#ifdef SHADOW2D_AFFINE
// The run's constants: its first line's reference points, BG2 and BG3's A, B, C, D, then flags, DISPCNT bits, BGCNT 2-3 and BLDCNT.
uniform ivec4 uAffineRef;
uniform ivec4 uAffineRot2;
uniform ivec4 uAffineRot3;
uniform uvec4 uAffineLine;
uniform int uAffineRow;
// set for a run of lines whose constants change: each fragment reads its line's from the block
uniform bool uAffinePerLine;
// The planes pass's stack without the BGs sampled here; bound on PlanesTex's unit, which this doesn't read.
uniform highp usampler2D StackTex;

int FloorDiv(int a, int b)
{
    return a >= 0 ? a / b : -((b - 1 - a) / b);
}

// DrawPixel_Accel's stack with v pushed in at position at (0 = top); the rest moves down and the third falls out.
void StackInsert(inout uint t0, inout uint t1, inout uint t2, uint v, int at)
{
    if (at == 0)
    {
        t2 = t1;
        t1 = t0;
        t0 = v;
    }
    else if (at == 1)
    {
        t2 = t1;
        t1 = v;
    }
    else if (at == 2)
        t2 = v;
}

void main()
{
    int row, nx;
    ivec2 sub;
    OutputPixel(row, nx, sub);
    int scale = int(u3DScale);
#ifdef WIDE
    // a carried wing pixel: everything is its edge column's, as for a Wide_Repeat one below
    if (CarriedWing(row, nx))
    {
        int ex = RepeatColumn(nx);
        fTexcoord.x += float(ex - nx);
        nx = ex;
    }
#endif

    uvec4 stack = texelFetch(StackTex, ivec2(nx + SHADOW_OFFSET, row), 0);
    uint t0 = stack.x, t1 = stack.y, t2 = stack.z;
    uint win = stack.w & 0xFFu;
    int at2 = int((stack.w >> 8) & 0x3u);
    int at3 = int((stack.w >> 10) & 0x3u);
    // a Wide_Repeat wing pixel: the planes pass's stack is its edge column's, and so is everything else
    if ((stack.w & 0x1000u) != 0u)
    {
        int ex = RepeatColumn(nx);
        fTexcoord.x += float(ex - nx);
        nx = ex;
    }

    // the line's latched reference points: the run's first line's plus a line's B and D a line
    ivec4 rot2 = uAffineRot2;
    ivec4 rot3 = uAffineRot3;
    ivec4 ref = uAffineRef + (row - uAffineRow) * ivec4(rot2.y, rot2.w, rot3.y, rot3.w);
    uvec4 line = uAffineLine;
    if (uAffinePerLine)
    {
        // or the line's own, from its block (Shadow2D::W_*), as PackAffineLine has them
        uvec4 s0 = texelFetch(LineStateTex, ivec2(0, row), 0);  // flags, frame, DISPCNT, BGCNT 0-1
        uvec4 s1 = texelFetch(LineStateTex, ivec2(1, row), 0);  // BGCNT 2-3
        uvec4 s2 = texelFetch(LineStateTex, ivec2(2, row), 0);  // BG3 scroll, BG2 reference point, BG3's X
        uvec4 s3 = texelFetch(LineStateTex, ivec2(3, row), 0);  // BG3's Y, BG2 rotation A-B, C-D, BG3 A-B
        uvec4 s4 = texelFetch(LineStateTex, ivec2(4, row), 0);  // BG3 rotation C-D
        uvec4 s5 = texelFetch(LineStateTex, ivec2(5, row), 0);  // BLDCNT with EVA and EVB
        uvec4 s6 = texelFetch(LineStateTex, ivec2(6, row), 0);  // EVY and backdrop
        ref = ivec4(AsInt(s2.y), AsInt(s2.z), AsInt(s2.w), AsInt(s3.x));
        rot2 = ivec4(S16(s3.y), S16(s3.y >> 16), S16(s3.z), S16(s3.z >> 16));
        rot3 = ivec4(S16(s3.w), S16(s3.w >> 16), S16(s4.x), S16(s4.x >> 16));
        line = uvec4(s0.x, (s0.z & 0x7F000000u) | (s6.x & 0xFFu), s1.x, s5.w);
    }
    uint flags = line.x;
    uint dispcnt = line.y & 0xFF000000u;
    uint evy = line.y & 0xFFu;
    uint bgcnt2 = line.z & 0xFFFFu;
    uint bgcnt3 = (line.z >> 16) & 0xFFFFu;
    bool unitB = (flags & 0x1u) != 0u;
    uint affineMask = (flags >> 25) & 0x3u;

    // Each BG at the sub-pixel's own position: rotX and rotY at the native pixel plus sub/scale of a step, in integers, floored.
    uint a2 = 0u, a3 = 0u;
    if (at2 < 3)
        a2 = RotBGPixel(2, ref.x + nx * rot2.x + FloorDiv(sub.x * rot2.x + sub.y * rot2.y, scale),
                           ref.y + nx * rot2.z + FloorDiv(sub.x * rot2.z + sub.y * rot2.w, scale),
                        (affineMask & 0x1u) == 0u, unitB, dispcnt, bgcnt2);
    if (at3 < 3)
        a3 = RotBGPixel(3, ref.z + nx * rot3.x + FloorDiv(sub.x * rot3.x + sub.y * rot3.y, scale),
                           ref.w + nx * rot3.z + FloorDiv(sub.x * rot3.z + sub.y * rot3.w, scale),
                        (affineMask & 0x2u) == 0u, unitB, dispcnt, bgcnt3);

    // The deeper one goes in first so the other's position still holds; in the same priority BG3 is drawn first, under BG2.
    if ((bgcnt3 & 0x3u) >= (bgcnt2 & 0x3u))
    {
        if (a3 != 0u) StackInsert(t0, t1, t2, a3, at3);
        if (a2 != 0u) StackInsert(t0, t1, t2, a2, at2);
    }
    else
    {
        if (a2 != 0u) StackInsert(t0, t1, t2, a2, at2);
        if (a3 != 0u) StackInsert(t0, t1, t2, a3, at3);
    }

#ifdef WIDE
    if ((nx < 0 || nx > 255) && !(Is2D(t0) || Is2D(t1) || Is2D(t2)))
    {
        oColor = ShadowWingColor();
        return;
    }
#endif

    uvec3 planes = StackPlanes(t0, t1, t2, unitB, line.w, evy, win);
    oColor = ShadowColor(planes.x, planes.y, planes.z, row);
}
#else
void main()
{
    int row, nx;
    ivec2 sub;
    OutputPixel(row, nx, sub);
#ifdef WIDE
    // a carried wing pixel: its edge column's planes and 3D, as for a Wide_Repeat one below
    if (CarriedWing(row, nx))
    {
        int ex = RepeatColumn(nx);
        fTexcoord.x += float(ex - nx);
        nx = ex;
    }
#endif

    // the quads only cover drawn lines, whose pixels the planes pass wrote
    uvec4 planes = texelFetch(PlanesTex, ivec2(nx + SHADOW_OFFSET, row), 0);
#ifdef WIDE
    // a Wide_Repeat wing pixel: its planes are its edge column's, and so is its 3D
    if ((planes.w & 2u) != 0u)
        fTexcoord.x += float(RepeatColumn(nx) - nx);
    else if (nx < 0 || nx > 255)
    {
        // A box carried past the edge: the edge column of the row the line takes its color from, 3D and brightness included.
        uint carry = nx < 0 ? texelFetch(LineStateTex, ivec2(0, row), 0).y : texelFetch(LineStateTex, ivec2(7, row), 0).w;
        int d = nx < 0 ? -nx : nx - 255;
        if ((carry & 0x80000000u) != 0u && d <= int((carry >> 20) & 0xFu))
        {
            int src = int(d <= int((carry >> 16) & 0xFu) ? carry & 0xFFu : (carry >> 8) & 0xFFu);
            int ex = nx < 0 ? 0 : 255;
            int line = row >= 192 ? row - 192 : row;
            fTexcoord += vec2(float(ex - nx), float(src - line));
            row += src - line;
            planes = texelFetch(PlanesTex, ivec2(ex + SHADOW_OFFSET, row), 0);
        }
        else if (planes.w == 0u)
        {
            oColor = ShadowWingColor();
            return;
        }
    }
#endif
    oColor = ShadowColor(planes.x, planes.y, planes.z, row);
}
#endif
#endif
)";

const char* kCompositorFS_Linear = R"(#version 140

uniform uint u3DScale;

uniform usampler2D ScreenTex;
uniform sampler2D _3DTex;

smooth in vec2 fTexcoord;

out vec4 oColor;

ivec4 Get3DPixel(vec2 pos)
{
    return ivec4(texelFetch(_3DTex, ivec2(pos*u3DScale), 0).bgra
         * vec4(63,63,63,31));
}

ivec4 GetFullPixel(ivec4 val1, ivec4 val2, ivec4 val3, ivec4 _3dpix)
{
    int compmode = val3.a & 0xF;
    int eva, evb, evy;

    if (compmode == 4)
    {
        // 3D on top, blending

        if (_3dpix.a > 0)
        {
            eva = (_3dpix.a & 0x1F) + 1;
            evb = 32 - eva;

            val1 = ((_3dpix * eva) + (val1 * evb)) >> 5;
            if (eva <= 16) val1 += ivec4(1,1,1,0);
            val1 = min(val1, 0x3F);
        }
        else
            val1 = val2;
    }
    else if (compmode == 1)
    {
        // 3D on bottom, blending

        if (_3dpix.a > 0)
        {
            eva = val3.g;
            evb = val3.b;

            val1 = ((val1 * eva) + (_3dpix * evb)) >> 4;
            val1 = min(val1, 0x3F);
        }
        else
            val1 = val2;
    }
    else if (compmode <= 3)
    {
        // 3D on top, normal/fade

        if (_3dpix.a > 0)
        {
            evy = val3.g;

            val1 = _3dpix;
            if      (compmode == 2) val1 += ((ivec4(0x3F,0x3F,0x3F,0) - val1) * evy) >> 4;
            else if (compmode == 3) val1 -= (val1 * evy) >> 4;
        }
        else
            val1 = val2;
    }

    return val1;
}

ivec4 imix(ivec4 a, ivec4 b, float x)
{
    return ivec4(vec4(a)*(1-x) + vec4(b)*x);
}

void main()
{
    ivec4 pixel = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord), 0));

    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, int(fTexcoord.y)), 0));
    int dispmode = mbright.b & 0x3;

    if (dispmode == 1)
    {
        ivec4 val1 = pixel;
        ivec4 val2 = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(256,0), 0));
        ivec4 val3 = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(512,0), 0));

        float xfract = fract(fTexcoord.x);
        float yfract = fract(fTexcoord.y);

        float xpos = val3.r + xfract;
        float ypos = mod(fTexcoord.y, 192);
        ivec4 _3dpix = Get3DPixel(vec2(xpos,ypos));

        ivec4 p00 = GetFullPixel(val1, val2, val3, _3dpix);

        int xdisp = 1 - int(step(255, fTexcoord.x));
        int ydisp = 1 - int(step(191, ypos));

        ivec4 p01 = GetFullPixel(ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+0  ,0), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+256,0), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+512,0), 0)),
                                 _3dpix);

        ivec4 p10 = GetFullPixel(ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(0+0  ,ydisp), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(0+256,ydisp), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(0+512,ydisp), 0)),
                                 _3dpix);

        ivec4 p11 = GetFullPixel(ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+0  ,ydisp), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+256,ydisp), 0)),
                                 ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(xdisp+512,ydisp), 0)),
                                 _3dpix);

        ivec4 pa = imix(p00, p01, xfract);
        ivec4 pb = imix(p10, p11, xfract);

        pixel = imix(pa, pb, yfract);
    }

    if (dispmode != 0)
    {
        int brightmode = mbright.g >> 6;
        if (brightmode == 1)
        {
            // up
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel += ((ivec4(0x3F,0x3F,0x3F,0) - pixel) * evy) >> 4;
        }
        else if (brightmode == 2)
        {
            // down
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel -= (pixel * evy) >> 4;
        }
    }

    pixel.rgb <<= 2;
    pixel.rgb |= (pixel.rgb >> 6);

    // TODO: filters

    oColor = vec4(vec3(pixel.bgr) / 255.0, 1.0);
}
)";






// HUGE TEST ZONE ARRLGD

const char* kCompositorVS_xBRZ = R"(#version 140

#define BLEND_NONE 0
#define BLEND_NORMAL 1
#define BLEND_DOMINANT 2
#define LUMINANCE_WEIGHT 1.0
#define EQUAL_COLOR_TOLERANCE 30.0/255.0
#define STEEP_DIRECTION_THRESHOLD 2.2
#define DOMINANT_DIRECTION_THRESHOLD 3.6

#if __VERSION__ >= 130
#define COMPAT_VARYING out
#define COMPAT_ATTRIBUTE in
#define COMPAT_TEXTURE texture
#else
#define COMPAT_VARYING varying
#define COMPAT_ATTRIBUTE attribute
#define COMPAT_TEXTURE texture2D
#endif

#ifdef GL_ES
#define COMPAT_PRECISION mediump
#else
#define COMPAT_PRECISION
#endif

COMPAT_ATTRIBUTE vec2 vPosition;
COMPAT_VARYING vec4 TEX0;
COMPAT_VARYING vec4 t1;
COMPAT_VARYING vec4 t2;
COMPAT_VARYING vec4 t3;
COMPAT_VARYING vec4 t4;
COMPAT_VARYING vec4 t5;
COMPAT_VARYING vec4 t6;
COMPAT_VARYING vec4 t7;

uniform COMPAT_PRECISION int FrameDirection;
uniform COMPAT_PRECISION int FrameCount;
uniform COMPAT_PRECISION vec2 OutputSize;
uniform COMPAT_PRECISION vec2 TextureSize;
uniform COMPAT_PRECISION vec2 InputSize;

// vertex compatibility #defines
#define vTexCoord TEX0.xy
#define SourceSize vec4(TextureSize, 1.0 / TextureSize) //either TextureSize or InputSize
#define outsize vec4(OutputSize, 1.0 / OutputSize)

void main()
{
    vec4 fpos;
    fpos.xy = vPosition;
    fpos.z = 0.0;
    fpos.w = 1.0;

    gl_Position = fpos;
    vec2 TexCoord = (vPosition + vec2(1.0, 1.0)) * (vec2(256.0, 384.0) / 2.0);


    //gl_Position = MVPMatrix * VertexCoord;
    //COL0 = COLOR;
    TEX0.xy = TexCoord.xy;
	vec2 ps = vec2(1,1);//vec2(SourceSize.z, SourceSize.w);
	float dx = ps.x;
	float dy = ps.y;

	 //  A1 B1 C1
	// A0 A  B  C C4
	// D0 D  E  F F4
	// G0 G  H  I I4
	 //  G5 H5 I5

	t1 = vTexCoord.xxxy + vec4( -dx, 0.0, dx,-2.0*dy); // A1 B1 C1
	t2 = vTexCoord.xxxy + vec4( -dx, 0.0, dx, -dy);    //  A  B  C
	t3 = vTexCoord.xxxy + vec4( -dx, 0.0, dx, 0.0);    //  D  E  F
	t4 = vTexCoord.xxxy + vec4( -dx, 0.0, dx, dy);     //  G  H  I
	t5 = vTexCoord.xxxy + vec4( -dx, 0.0, dx, 2.0*dy); // G5 H5 I5
	t6 = vTexCoord.xyyy + vec4(-2.0*dx,-dy, 0.0, dy);  // A0 D0 G0
	t7 = vTexCoord.xyyy + vec4( 2.0*dx,-dy, 0.0, dy);  // C4 F4 I4
}
)";

const char* kCompositorFS_xBRZ = R"(#version 140

#define BLEND_NONE 0
#define BLEND_NORMAL 1
#define BLEND_DOMINANT 2
#define LUMINANCE_WEIGHT 1.0
#define EQUAL_COLOR_TOLERANCE 30.0/255.0
#define STEEP_DIRECTION_THRESHOLD 2.2
#define DOMINANT_DIRECTION_THRESHOLD 3.6

#if __VERSION__ >= 130
#define COMPAT_VARYING in
//#define COMPAT_TEXTURE texture
#define FragColor oColor
#else
#define COMPAT_VARYING varying
#define FragColor gl_FragColor
//#define COMPAT_TEXTURE texture2D
#endif

#ifdef GL_ES
#ifdef GL_FRAGMENT_PRECISION_HIGH
precision highp float;
#else
precision mediump float;
#endif
#define COMPAT_PRECISION mediump
#else
#define COMPAT_PRECISION
#endif

uniform uint u3DScale;

uniform usampler2D ScreenTex;
uniform sampler2D _3DTex;

smooth in vec2 fTexcoord;

out vec4 oColor;

//uniform COMPAT_PRECISION vec2 OutputSize;
//uniform COMPAT_PRECISION vec2 TextureSize;
#define TextureSize vec2(256,384)
//uniform COMPAT_PRECISION vec2 InputSize;
//uniform sampler2D Texture;
#define Texture 1312
COMPAT_VARYING vec4 TEX0;
COMPAT_VARYING vec4 t1;
COMPAT_VARYING vec4 t2;
COMPAT_VARYING vec4 t3;
COMPAT_VARYING vec4 t4;
COMPAT_VARYING vec4 t5;
COMPAT_VARYING vec4 t6;
COMPAT_VARYING vec4 t7;

// fragment compatibility #defines
#define Source Texture
#define vTexCoord TEX0.xy

#define SourceSize vec4(TextureSize, 1.0 / TextureSize) //either TextureSize or InputSize
#define outsize vec4(OutputSize, 1.0 / OutputSize)

	const float  one_sixth = 1.0 / 6.0;
	const float  two_sixth = 2.0 / 6.0;
	const float four_sixth = 4.0 / 6.0;
	const float five_sixth = 5.0 / 6.0;

vec4 Get2DPixel(vec2 texcoord, int level)
{
    ivec4 pixel = ivec4(texelFetch(ScreenTex, ivec2(texcoord) + ivec2(level*256,0), 0));

    return vec4(pixel) / vec4(63.0, 63.0, 63.0, 31.0);
}

ivec4 Get3DPixel(vec2 pos)
{
    return ivec4(texelFetch(_3DTex, ivec2(pos*u3DScale), 0).bgra
         * vec4(63,63,63,31));
}

float reduce(const vec3 color)
{
    return dot(color, vec3(65536.0, 256.0, 1.0));
}

float DistYCbCr(const vec3 pixA, const vec3 pixB)
{
    const vec3 w = vec3(0.2627, 0.6780, 0.0593);
    const float scaleB = 0.5 / (1.0 - w.b);
    const float scaleR = 0.5 / (1.0 - w.r);
    vec3 diff = pixA - pixB;
    float Y = dot(diff, w);
    float Cb = scaleB * (diff.b - Y);
    float Cr = scaleR * (diff.r - Y);

    return sqrt( ((LUMINANCE_WEIGHT * Y) * (LUMINANCE_WEIGHT * Y)) + (Cb * Cb) + (Cr * Cr) );
}

bool IsPixEqual(const vec3 pixA, const vec3 pixB)
{
    return (DistYCbCr(pixA, pixB) < EQUAL_COLOR_TOLERANCE);
}

bool IsBlendingNeeded(const ivec4 blend)
{
    return any(notEqual(blend, ivec4(BLEND_NONE)));
}

//---------------------------------------
// Input Pixel Mapping:    --|21|22|23|--
//                         19|06|07|08|09
//                         18|05|00|01|10
//                         17|04|03|02|11
//                         --|15|14|13|--
//
// Output Pixel Mapping: 20|21|22|23|24|25
//                       19|06|07|08|09|26
//                       18|05|00|01|10|27
//                       17|04|03|02|11|28
//                       16|15|14|13|12|29
//                       35|34|33|32|31|30

ivec4 GetFiltered2DPixel(int level)
{
    vec2 f = fract(vTexCoord.xy);// * SourceSize.xy);

    //---------------------------------------
    // Input Pixel Mapping:  20|21|22|23|24
    //                       19|06|07|08|09
    //                       18|05|00|01|10
    //                       17|04|03|02|11
    //                       16|15|14|13|12

    vec3 src[25];

    src[21] = Get2DPixel(t1.xw, level).rgb;
    src[22] = Get2DPixel(t1.yw, level).rgb;
    src[23] = Get2DPixel(t1.zw, level).rgb;
    src[ 6] = Get2DPixel(t2.xw, level).rgb;
    src[ 7] = Get2DPixel(t2.yw, level).rgb;
    src[ 8] = Get2DPixel(t2.zw, level).rgb;
    src[ 5] = Get2DPixel(t3.xw, level).rgb;
    src[ 0] = Get2DPixel(t3.yw, level).rgb;
    src[ 1] = Get2DPixel(t3.zw, level).rgb;
    src[ 4] = Get2DPixel(t4.xw, level).rgb;
    src[ 3] = Get2DPixel(t4.yw, level).rgb;
    src[ 2] = Get2DPixel(t4.zw, level).rgb;
    src[15] = Get2DPixel(t5.xw, level).rgb;
    src[14] = Get2DPixel(t5.yw, level).rgb;
    src[13] = Get2DPixel(t5.zw, level).rgb;
    src[19] = Get2DPixel(t6.xy, level).rgb;
    src[18] = Get2DPixel(t6.xz, level).rgb;
    src[17] = Get2DPixel(t6.xw, level).rgb;
    src[ 9] = Get2DPixel(t7.xy, level).rgb;
    src[10] = Get2DPixel(t7.xz, level).rgb;
    src[11] = Get2DPixel(t7.xw, level).rgb;

    float v[9];
    v[0] = reduce(src[0]);
    v[1] = reduce(src[1]);
    v[2] = reduce(src[2]);
    v[3] = reduce(src[3]);
    v[4] = reduce(src[4]);
    v[5] = reduce(src[5]);
    v[6] = reduce(src[6]);
    v[7] = reduce(src[7]);
    v[8] = reduce(src[8]);

    ivec4 blendResult = ivec4(BLEND_NONE);

    // Preprocess corners
    // Pixel Tap Mapping: --|--|--|--|--
    //                    --|--|07|08|--
    //                    --|05|00|01|10
    //                    --|04|03|02|11
    //                    --|--|14|13|--
    // Corner (1, 1)
    if ( ((v[0] == v[1] && v[3] == v[2]) || (v[0] == v[3] && v[1] == v[2])) == false)
    {
        float dist_03_01 = DistYCbCr(src[ 4], src[ 0]) + DistYCbCr(src[ 0], src[ 8]) + DistYCbCr(src[14], src[ 2]) + DistYCbCr(src[ 2], src[10]) + (4.0 * DistYCbCr(src[ 3], src[ 1]));
        float dist_00_02 = DistYCbCr(src[ 5], src[ 3]) + DistYCbCr(src[ 3], src[13]) + DistYCbCr(src[ 7], src[ 1]) + DistYCbCr(src[ 1], src[11]) + (4.0 * DistYCbCr(src[ 0], src[ 2]));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_03_01) < dist_00_02;
        blendResult[2] = ((dist_03_01 < dist_00_02) && (v[0] != v[1]) && (v[0] != v[3])) ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL) : BLEND_NONE;
    }

    // Pixel Tap Mapping: --|--|--|--|--
    //                    --|06|07|--|--
    //                    18|05|00|01|--
    //                    17|04|03|02|--
    //                    --|15|14|--|--
    // Corner (0, 1)
    if ( ((v[5] == v[0] && v[4] == v[3]) || (v[5] == v[4] && v[0] == v[3])) == false)
    {
        float dist_04_00 = DistYCbCr(src[17], src[ 5]) + DistYCbCr(src[ 5], src[ 7]) + DistYCbCr(src[15], src[ 3]) + DistYCbCr(src[ 3], src[ 1]) + (4.0 * DistYCbCr(src[ 4], src[ 0]));
        float dist_05_03 = DistYCbCr(src[18], src[ 4]) + DistYCbCr(src[ 4], src[14]) + DistYCbCr(src[ 6], src[ 0]) + DistYCbCr(src[ 0], src[ 2]) + (4.0 * DistYCbCr(src[ 5], src[ 3]));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_05_03) < dist_04_00;
        blendResult[3] = ((dist_04_00 > dist_05_03) && (v[0] != v[5]) && (v[0] != v[3])) ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL) : BLEND_NONE;
    }

    // Pixel Tap Mapping: --|--|22|23|--
    //                    --|06|07|08|09
    //                    --|05|00|01|10
    //                    --|--|03|02|--
    //                    --|--|--|--|--
    // Corner (1, 0)
    if ( ((v[7] == v[8] && v[0] == v[1]) || (v[7] == v[0] && v[8] == v[1])) == false)
    {
        float dist_00_08 = DistYCbCr(src[ 5], src[ 7]) + DistYCbCr(src[ 7], src[23]) + DistYCbCr(src[ 3], src[ 1]) + DistYCbCr(src[ 1], src[ 9]) + (4.0 * DistYCbCr(src[ 0], src[ 8]));
        float dist_07_01 = DistYCbCr(src[ 6], src[ 0]) + DistYCbCr(src[ 0], src[ 2]) + DistYCbCr(src[22], src[ 8]) + DistYCbCr(src[ 8], src[10]) + (4.0 * DistYCbCr(src[ 7], src[ 1]));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_07_01) < dist_00_08;
        blendResult[1] = ((dist_00_08 > dist_07_01) && (v[0] != v[7]) && (v[0] != v[1])) ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL) : BLEND_NONE;
    }

    // Pixel Tap Mapping: --|21|22|--|--
    //                    19|06|07|08|--
    //                    18|05|00|01|--
    //                    --|04|03|--|--
    //                    --|--|--|--|--
    // Corner (0, 0)
    if ( ((v[6] == v[7] && v[5] == v[0]) || (v[6] == v[5] && v[7] == v[0])) == false)
    {
        float dist_05_07 = DistYCbCr(src[18], src[ 6]) + DistYCbCr(src[ 6], src[22]) + DistYCbCr(src[ 4], src[ 0]) + DistYCbCr(src[ 0], src[ 8]) + (4.0 * DistYCbCr(src[ 5], src[ 7]));
        float dist_06_00 = DistYCbCr(src[19], src[ 5]) + DistYCbCr(src[ 5], src[ 3]) + DistYCbCr(src[21], src[ 7]) + DistYCbCr(src[ 7], src[ 1]) + (4.0 * DistYCbCr(src[ 6], src[ 0]));
        bool dominantGradient = (DOMINANT_DIRECTION_THRESHOLD * dist_05_07) < dist_06_00;
        blendResult[0] = ((dist_05_07 < dist_06_00) && (v[0] != v[5]) && (v[0] != v[7])) ? ((dominantGradient) ? BLEND_DOMINANT : BLEND_NORMAL) : BLEND_NONE;
    }

    vec3 dst[16];
    dst[ 0] = src[0];
    dst[ 1] = src[0];
    dst[ 2] = src[0];
    dst[ 3] = src[0];
    dst[ 4] = src[0];
    dst[ 5] = src[0];
    dst[ 6] = src[0];
    dst[ 7] = src[0];
    dst[ 8] = src[0];
    dst[ 9] = src[0];
    dst[10] = src[0];
    dst[11] = src[0];
    dst[12] = src[0];
    dst[13] = src[0];
    dst[14] = src[0];
    dst[15] = src[0];

    // Scale pixel
    if (IsBlendingNeeded(blendResult) == true)
    {
        float dist_01_04 = DistYCbCr(src[1], src[4]);
        float dist_03_08 = DistYCbCr(src[3], src[8]);
        bool haveShallowLine = (STEEP_DIRECTION_THRESHOLD * dist_01_04 <= dist_03_08) && (v[0] != v[4]) && (v[5] != v[4]);
        bool haveSteepLine   = (STEEP_DIRECTION_THRESHOLD * dist_03_08 <= dist_01_04) && (v[0] != v[8]) && (v[7] != v[8]);
        bool needBlend = (blendResult[2] != BLEND_NONE);
        bool doLineBlend = (  blendResult[2] >= BLEND_DOMINANT ||
                           ((blendResult[1] != BLEND_NONE && !IsPixEqual(src[0], src[4])) ||
                             (blendResult[3] != BLEND_NONE && !IsPixEqual(src[0], src[8])) ||
                             (IsPixEqual(src[4], src[3]) && IsPixEqual(src[3], src[2]) && IsPixEqual(src[2], src[1]) && IsPixEqual(src[1], src[8]) && IsPixEqual(src[0], src[2]) == false) ) == false );

        vec3 blendPix = ( DistYCbCr(src[0], src[1]) <= DistYCbCr(src[0], src[3]) ) ? src[1] : src[3];
        dst[ 2] = mix(dst[ 2], blendPix, (needBlend && doLineBlend) ? ((haveShallowLine) ? ((haveSteepLine) ? 1.0/3.0 : 0.25) : ((haveSteepLine) ? 0.25 : 0.00)) : 0.00);
        dst[ 9] = mix(dst[ 9], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.25 : 0.00);
        dst[10] = mix(dst[10], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.75 : 0.00);
        dst[11] = mix(dst[11], blendPix, (needBlend) ? ((doLineBlend) ? ((haveSteepLine) ? 1.00 : ((haveShallowLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[12] = mix(dst[12], blendPix, (needBlend) ? ((doLineBlend) ? 1.00 : 0.6848532563) : 0.00);
        dst[13] = mix(dst[13], blendPix, (needBlend) ? ((doLineBlend) ? ((haveShallowLine) ? 1.00 : ((haveSteepLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[14] = mix(dst[14], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.75 : 0.00);
        dst[15] = mix(dst[15], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.25 : 0.00);

        dist_01_04 = DistYCbCr(src[7], src[2]);
        dist_03_08 = DistYCbCr(src[1], src[6]);
        haveShallowLine = (STEEP_DIRECTION_THRESHOLD * dist_01_04 <= dist_03_08) && (v[0] != v[2]) && (v[3] != v[2]);
        haveSteepLine   = (STEEP_DIRECTION_THRESHOLD * dist_03_08 <= dist_01_04) && (v[0] != v[6]) && (v[5] != v[6]);
        needBlend = (blendResult[1] != BLEND_NONE);
        doLineBlend = (  blendResult[1] >= BLEND_DOMINANT ||
                      !((blendResult[0] != BLEND_NONE && !IsPixEqual(src[0], src[2])) ||
                        (blendResult[2] != BLEND_NONE && !IsPixEqual(src[0], src[6])) ||
                        (IsPixEqual(src[2], src[1]) && IsPixEqual(src[1], src[8]) && IsPixEqual(src[8], src[7]) && IsPixEqual(src[7], src[6]) && !IsPixEqual(src[0], src[8])) ) );

        blendPix = ( DistYCbCr(src[0], src[7]) <= DistYCbCr(src[0], src[1]) ) ? src[7] : src[1];
        dst[ 1] = mix(dst[ 1], blendPix, (needBlend && doLineBlend) ? ((haveShallowLine) ? ((haveSteepLine) ? 1.0/3.0 : 0.25) : ((haveSteepLine) ? 0.25 : 0.00)) : 0.00);
        dst[ 6] = mix(dst[ 6], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.25 : 0.00);
        dst[ 7] = mix(dst[ 7], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.75 : 0.00);
        dst[ 8] = mix(dst[ 8], blendPix, (needBlend) ? ((doLineBlend) ? ((haveSteepLine) ? 1.00 : ((haveShallowLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[ 9] = mix(dst[ 9], blendPix, (needBlend) ? ((doLineBlend) ? 1.00 : 0.6848532563) : 0.00);
        dst[10] = mix(dst[10], blendPix, (needBlend) ? ((doLineBlend) ? ((haveShallowLine) ? 1.00 : ((haveSteepLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[11] = mix(dst[11], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.75 : 0.00);
        dst[12] = mix(dst[12], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.25 : 0.00);

        dist_01_04 = DistYCbCr(src[5], src[8]);
        dist_03_08 = DistYCbCr(src[7], src[4]);
        haveShallowLine = (STEEP_DIRECTION_THRESHOLD * dist_01_04 <= dist_03_08) && (v[0] != v[8]) && (v[1] != v[8]);
        haveSteepLine   = (STEEP_DIRECTION_THRESHOLD * dist_03_08 <= dist_01_04) && (v[0] != v[4]) && (v[3] != v[4]);
        needBlend = (blendResult[0] != BLEND_NONE);
        doLineBlend = (  blendResult[0] >= BLEND_DOMINANT ||
                      !((blendResult[3] != BLEND_NONE && !IsPixEqual(src[0], src[8])) ||
                        (blendResult[1] != BLEND_NONE && !IsPixEqual(src[0], src[4])) ||
                        (IsPixEqual(src[8], src[7]) && IsPixEqual(src[7], src[6]) && IsPixEqual(src[6], src[5]) && IsPixEqual(src[5], src[4]) && !IsPixEqual(src[0], src[6])) ) );

        blendPix = ( DistYCbCr(src[0], src[5]) <= DistYCbCr(src[0], src[7]) ) ? src[5] : src[7];
        dst[ 0] = mix(dst[ 0], blendPix, (needBlend && doLineBlend) ? ((haveShallowLine) ? ((haveSteepLine) ? 1.0/3.0 : 0.25) : ((haveSteepLine) ? 0.25 : 0.00)) : 0.00);
        dst[15] = mix(dst[15], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.25 : 0.00);
        dst[ 4] = mix(dst[ 4], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.75 : 0.00);
        dst[ 5] = mix(dst[ 5], blendPix, (needBlend) ? ((doLineBlend) ? ((haveSteepLine) ? 1.00 : ((haveShallowLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[ 6] = mix(dst[ 6], blendPix, (needBlend) ? ((doLineBlend) ? 1.00 : 0.6848532563) : 0.00);
        dst[ 7] = mix(dst[ 7], blendPix, (needBlend) ? ((doLineBlend) ? ((haveShallowLine) ? 1.00 : ((haveSteepLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[ 8] = mix(dst[ 8], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.75 : 0.00);
        dst[ 9] = mix(dst[ 9], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.25 : 0.00);


        dist_01_04 = DistYCbCr(src[3], src[6]);
        dist_03_08 = DistYCbCr(src[5], src[2]);
        haveShallowLine = (STEEP_DIRECTION_THRESHOLD * dist_01_04 <= dist_03_08) && (v[0] != v[6]) && (v[7] != v[6]);
        haveSteepLine   = (STEEP_DIRECTION_THRESHOLD * dist_03_08 <= dist_01_04) && (v[0] != v[2]) && (v[1] != v[2]);
        needBlend = (blendResult[3] != BLEND_NONE);
        doLineBlend = (  blendResult[3] >= BLEND_DOMINANT ||
                      !((blendResult[2] != BLEND_NONE && !IsPixEqual(src[0], src[6])) ||
                        (blendResult[0] != BLEND_NONE && !IsPixEqual(src[0], src[2])) ||
                        (IsPixEqual(src[6], src[5]) && IsPixEqual(src[5], src[4]) && IsPixEqual(src[4], src[3]) && IsPixEqual(src[3], src[2]) && !IsPixEqual(src[0], src[4])) ) );

        blendPix = ( DistYCbCr(src[0], src[3]) <= DistYCbCr(src[0], src[5]) ) ? src[3] : src[5];
        dst[ 3] = mix(dst[ 3], blendPix, (needBlend && doLineBlend) ? ((haveShallowLine) ? ((haveSteepLine) ? 1.0/3.0 : 0.25) : ((haveSteepLine) ? 0.25 : 0.00)) : 0.00);
        dst[12] = mix(dst[12], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.25 : 0.00);
        dst[13] = mix(dst[13], blendPix, (needBlend && doLineBlend && haveSteepLine) ? 0.75 : 0.00);
        dst[14] = mix(dst[14], blendPix, (needBlend) ? ((doLineBlend) ? ((haveSteepLine) ? 1.00 : ((haveShallowLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[15] = mix(dst[15], blendPix, (needBlend) ? ((doLineBlend) ? 1.00 : 0.6848532563) : 0.00);
        dst[ 4] = mix(dst[ 4], blendPix, (needBlend) ? ((doLineBlend) ? ((haveShallowLine) ? 1.00 : ((haveSteepLine) ? 0.75 : 0.50)) : 0.08677704501) : 0.00);
        dst[ 5] = mix(dst[ 5], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.75 : 0.00);
        dst[ 6] = mix(dst[ 6], blendPix, (needBlend && doLineBlend && haveShallowLine) ? 0.25 : 0.00);
    }

    vec3 res = mix( mix( mix( mix(dst[ 6], dst[ 7], step(0.25, f.x)), mix(dst[ 8], dst[ 9], step(0.75, f.x)), step(0.50, f.x)),
                                 mix( mix(dst[ 5], dst[ 0], step(0.25, f.x)), mix(dst[ 1], dst[10], step(0.75, f.x)), step(0.50, f.x)), step(0.25, f.y)),
                            mix( mix( mix(dst[ 4], dst[ 3], step(0.25, f.x)), mix(dst[ 2], dst[11], step(0.75, f.x)), step(0.50, f.x)),
                                 mix( mix(dst[15], dst[14], step(0.25, f.x)), mix(dst[13], dst[12], step(0.75, f.x)), step(0.50, f.x)), step(0.75, f.y)),
                                                                                                                                        step(0.50, f.y));

    return ivec4(res * vec3(63,63,63), 0);
}


void main()
{
    vec2 fTexcoord = vTexCoord.xy;

    ivec4 pixel;// = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord), 0));

    ivec4 mbright = ivec4(texelFetch(ScreenTex, ivec2(256*3, int(fTexcoord.y)), 0));
    int dispmode = mbright.b & 0x3;

    if (dispmode == 1)
    {
        ivec4 val1;// = pixel;
        //ivec4 val2 = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(256,0), 0));
        ivec4 val3 = ivec4(texelFetch(ScreenTex, ivec2(fTexcoord) + ivec2(512,0), 0));

        int compmode = val3.a & 0xF;
        int eva, evb, evy;

        float xpos = val3.r + fract(fTexcoord.x);
        float ypos = mod(fTexcoord.y, 192);
        ivec4 _3dpix = Get3DPixel(vec2(xpos, ypos));

        if (compmode == 4)
        {
            // 3D on top, blending

            if (_3dpix.a > 0)
            {
                eva = (_3dpix.a & 0x1F) + 1;
                if (eva == 32)
                {
                    val1 = _3dpix;
                }
                else
                {
                    evb = 32 - eva;

                    val1 = GetFiltered2DPixel(0);

                    val1 = ((_3dpix * eva) + (val1 * evb)) >> 5;
                    if (eva <= 16) val1 += ivec4(1,1,1,0);
                    val1 = min(val1, 0x3F);
                }
            }
            else
                val1 = GetFiltered2DPixel(1);
        }
        else if (compmode == 1)
        {
            // 3D on bottom, blending

            if (_3dpix.a > 0)
            {
                eva = val3.g;
                evb = val3.b;

                val1 = GetFiltered2DPixel(0);

                val1 = ((val1 * eva) + (_3dpix * evb)) >> 4;
                val1 = min(val1, 0x3F);
            }
            else
                val1 = GetFiltered2DPixel(1);
        }
        else if (compmode <= 3)
        {
            // 3D on top, normal/fade

            if (_3dpix.a > 0)
            {
                evy = val3.g;

                val1 = _3dpix;
                if      (compmode == 2) val1 += ((ivec4(0x3F,0x3F,0x3F,0) - val1) * evy) >> 4;
                else if (compmode == 3) val1 -= (val1 * evy) >> 4;
            }
            else
                val1 = GetFiltered2DPixel(1);
        }
        else
            val1 = GetFiltered2DPixel(0);

        pixel = val1;
    }
    else
    {
        pixel = GetFiltered2DPixel(0);
    }

    if (dispmode != 0)
    {
        int brightmode = mbright.g >> 6;
        if (brightmode == 1)
        {
            // up
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel += ((ivec4(0x3F,0x3F,0x3F,0) - pixel) * evy) >> 4;
        }
        else if (brightmode == 2)
        {
            // down
            int evy = mbright.r & 0x1F;
            if (evy > 16) evy = 16;

            pixel -= (pixel * evy) >> 4;
        }
    }

    pixel.rgb <<= 2;
    pixel.rgb |= (pixel.rgb >> 6);

    FragColor = vec4(vec3(pixel.bgr) / 255.0, 1.0);
}
)";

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

#endif // GPU_OPENGL_SHADERS_H
