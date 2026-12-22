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



}

#endif // GPU_OPENGL_SHADERS_H
