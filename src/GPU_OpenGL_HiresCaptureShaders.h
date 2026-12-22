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

#ifndef GPU_OPENGL_HIRESCAPTURESHADERS_H
#define GPU_OPENGL_HIRESCAPTURESHADERS_H

// The strings are inline: the hi-res capture and the filtered 2D pre-passes both use kHiresCaptureVS.
namespace melonDS
{
// Hi-res display capture: the capture pass redoes a frame's display capture at the 3D scale into a GL_R16UI bank copy.
inline const char* kHiresCaptureVS = R"(#version 320 es

void main()
{
    vec2 pos = vec2(float((gl_VertexID & 1) << 2), float((gl_VertexID & 2) << 1)) - 1.0;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)";

// The capture fragment shader makes the bank word DoCapture would make for this hi-res texel, with the same integer maths.
inline const char* kHiresCaptureFS_Head = R"(#version 320 es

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

inline const char* kHiresCaptureFS_Main = R"(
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

}

#endif // GPU_OPENGL_HIRESCAPTURESHADERS_H
