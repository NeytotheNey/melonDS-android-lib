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

#ifndef GPU3D_COMPUTE_SPORKSHADERS
#define GPU3D_COMPUTE_SPORKSHADERS

#include <string>

#include "GPU3D_Compute_shaders.h"

namespace melonDS
{

namespace ComputeRendererShaders
{

/*
    SporkGL (GPU::SporkGL, GPU3D_Compute_Spork.cpp): the GPU's rasteriser picks the pixels, each
    polygon's grown hull drawn in polygon order, and a fragment shader runs Rasterise's per-pixel
    body and DepthBlend's visit, the same text as Compute's programs, on the state framebuffer fetch
    gives. so it does what DepthBlend's walk over the bin masks does, in the same order on the same
    values. the state is three RG32UI targets with DepthBlend's six words and an R32UI one with the
    stencil and prevIsShadowMask, which the final pass reads (FinalFromTexturesHead) instead of
    ResultValue
*/

// a triangle's corner: x and y in pixels, and in z the polygon's index (bits 0 to 15), in batched
// programs with its texture unit above bit 15. ScreenWidth, ScreenHeight and MaxVariants are
// defines put before it. it reads the polygon's words and hands the fragment shader
// the fields it uses as flat varyings, so the fragment shader reads no polygon buffer (and a vertex
// shader no storage block, which Mali doesn't allow)
inline const char* const SporkVertex = R"(
layout (location = 0) in ivec3 SporkCorner;

// RenderPolygonMemory as R32UI texels: a polygon's 10 words, Polygon's fields in order, from its
// index times 10 (ComputeRenderer::DrawSpork)
layout (binding = 1) uniform highp usamplerBuffer SporkPolygonWords;
// Rasterise's InvTextureSize uniform for each of the render's variants, in .xy
layout (std140, binding = 1) uniform SporkVariantBlock
{
    vec4 SporkInvTextureSize[MaxVariants];
};

// the fields the fragment shader uses: all but Variant, which picks InvTextureSize here
flat out highp ivec4 vPolygonA; // FirstXSpan, YTop, YBot, XMin
flat out highp ivec3 vPolygonB; // XMax, XMinY, XMaxY
flat out highp uint vPolygonAttr;
flat out highp float vPolygonLayer;
flat out highp vec2 InvTextureSize;
#ifdef SporkBatchDraws
// the polygon's texture unit in its draw, counted from SporkTextures' first (ComputeRenderer::PlanSporkBatches)
flat out highp uint vUnit;
#endif

uint PolygonWord(int first, int field)
{
    return texelFetch(SporkPolygonWords, first + field).x;
}

void main()
{
#ifdef SporkBatchDraws
    // the polygon's index in bits 0 to 15, its unit above them
    int first = (SporkCorner.z & 0xFFFF) * 10;
    vUnit = uint(SporkCorner.z) >> 16;
#else
    int first = SporkCorner.z * 10;
#endif
    // the int fields' bits as they are, as an int read from the buffer has them
    vPolygonA = ivec4(PolygonWord(first, 0), PolygonWord(first, 1), PolygonWord(first, 2), PolygonWord(first, 3));
    vPolygonB = ivec3(PolygonWord(first, 4), PolygonWord(first, 5), PolygonWord(first, 6));
    InvTextureSize = SporkInvTextureSize[int(PolygonWord(first, 7))].xy;
    vPolygonAttr = PolygonWord(first, 8);
    vPolygonLayer = uintBitsToFloat(PolygonWord(first, 9));
    gl_Position = vec4(vec2(SporkCorner.xy) * vec2(2.0 / float(ScreenWidth), 2.0 / float(ScreenHeight)) - 1.0, 0.0, 1.0);
}
)";

// with Rasterise defined, so Common and XSpanSetupBuffer have the functions Rasterise's programs
// have, and a kind's defines as Rasterise's (ComputeRenderer::CompileSporkStep). the bin test after
// coverage, DivB and textureLod are always on
inline const std::string SporkFragment = R"(
#define SporkBinAfterCover
#define SporkDivB
#define SporkTextureLod
)" + PolygonStruct + XSpanSetupBuffer + TileAttrPacking + R"(
// the layers DepthBlend keeps per pixel, .x the first and .y the second (uvec4: Adreno rejects
// an inout uvec2), and the stencil (bits 0-1) with prevIsShadowMask (bit 2)
layout (location = 0) inout highp uvec4 SporkColor;
layout (location = 1) inout highp uvec4 SporkDepth;
layout (location = 2) inout highp uvec4 SporkAttr;
layout (location = 3) inout highp uvec4 SporkStencil;

// the polygon's fields from the vertex shader (SporkVertex), and its variant's InvTextureSize
flat in highp ivec4 vPolygonA;
flat in highp ivec3 vPolygonB;
flat in highp uint vPolygonAttr;
flat in highp float vPolygonLayer;
flat in highp vec2 InvTextureSize;

// the polygon as main makes it from those, so the shared lines' Polygons[polygonIdx] reads them,
// with polygonIdx 0
Polygon Polygons[1];

layout (binding = 0) uniform highp usampler2DArray CurrentTexture;

#if defined(SporkBatchDraws) && defined(UseTexture)
// batched draws: the draw's textures on units 3 to 10 (ComputeRenderer::SporkMaxBatchUnits), each
// with its sampler, and the polygon's unit. GLSL ES indexes a sampler array only with a value that
// is the same for the whole draw, so a switch with constant indices picks it. the same texture and
// sampler on another unit give the same texel
flat in highp uint vUnit;
layout (binding = 3) uniform highp usampler2DArray SporkTextures[8];

uvec4 SporkTexel(vec3 coord)
{
    uvec4 texel;
    switch (vUnit)
    {
    case 7U: texel = textureLod(SporkTextures[7], coord, 0.0); break;
    case 6U: texel = textureLod(SporkTextures[6], coord, 0.0); break;
    case 5U: texel = textureLod(SporkTextures[5], coord, 0.0); break;
    case 4U: texel = textureLod(SporkTextures[4], coord, 0.0); break;
    case 3U: texel = textureLod(SporkTextures[3], coord, 0.0); break;
    case 2U: texel = textureLod(SporkTextures[2], coord, 0.0); break;
    case 1U: texel = textureLod(SporkTextures[1], coord, 0.0); break;
    default: texel = textureLod(SporkTextures[0], coord, 0.0); break;
    }
    return texel;
}
#endif

// ComputeRenderer::SetColorDither, not hardware behaviour. no layout location: Adreno's framebuffer
// fetch takes uniform locations of its own, which explicit ones can collide with (looked up)
uniform uint ColorDither;

)" + DitherFunctions + R"(

// the raster body's tile memory, one pixel's worth: what it stores, the visit reads
uint SporkTileDepth;
#define TileDepth(i) SporkTileDepth
#ifndef OptPackAttr
uint AttrTiles[1];
#endif

#ifdef SporkRowBin
// GPU::SporkRowBin: the x range of the row that passes both of the tests below, from the
// SporkRowBin pass, lo | hi << 16
layout (binding = 2) uniform highp usamplerBuffer SporkRowBins;

bool BinnedPixel(ivec2 position, uint polygonIdx)
{
    uint range = texelFetch(SporkRowBins, Polygons[polygonIdx].FirstXSpan + position.y - Polygons[polygonIdx].YTop).x;
    uint x = uint(position.x);
    return x >= (range & 0xFFFFU) && x <= (range >> 16);
}
#else
)" + BinPolygonFunction + R"(

// Compute's binning (BinCombined with computebin 0 or 1): a polygon is visited in a fine tile only if
// BinPolygon takes it for the tile's coarse tile and then for the fine tile
bool BinnedPixel(ivec2 position, uint polygonIdx)
{
    Polygon polygon = Polygons[polygonIdx];
    ivec2 coarseTopLeft = (position / ivec2(CoarseTileW, CoarseTileH)) * ivec2(CoarseTileW, CoarseTileH);
    ivec2 coarseBotRight = coarseTopLeft + ivec2(CoarseTileW-1, CoarseTileH-1);
    ivec2 fineTile = (position - coarseTopLeft) / ivec2(TileSize, TileSize);
    ivec2 fineTileTopLeft = coarseTopLeft + fineTile * ivec2(TileSize, TileSize);
    ivec2 fineTileBotRight = fineTileTopLeft + ivec2(TileSize-1, TileSize-1);
    return BinPolygon(polygon, coarseTopLeft, coarseBotRight) && BinPolygon(polygon, fineTileTopLeft, fineTileBotRight);
}
#endif

// divide B: the quotient (x*W0 << 8) / den is at most 256, so a float estimate is within 1 of it,
// and one 64-bit multiply-back decides the correction. a = x*W0, num = (numHi, numLo) = a << 8.
// the app repo's tools/divcheck/divcheck.cpp checked it equal to Div64_32_32 for W0 and W1 up to
// 0xFFFF and spans up to 4096 pixels; outside that CalcYFactorXB keeps the exact divide
uint DivB(uint a, uint numHi, uint numLo, uint den)
{
    uint q = uint(float(a) * 256.0 / float(den));
    uint pHi, pLo;
    umulExtended(q, den, pHi, pLo);
    uint rLo = numLo - pLo;
    uint rHi = numHi - pHi - (numLo < pLo ? 1U : 0U);
    if (int(rHi) < 0)
        q -= 1U;
    else if (rHi != 0U || rLo >= den)
        q += 1U;
    return q;
}

// CalcYFactorX with DivB on divcheck's range
int CalcYFactorXB(XSpanSetup span, int x)
{
    x -= span.X0;

    if (span.X0 != span.X1)
    {
        uint numLo = uint(x) * uint(span.W0);
        uint numHi = 0U;
        numHi |= numLo >> (32-YFactorShift);
        numLo <<= YFactorShift;

        uint den = uint(x) * uint(span.W0) + uint(span.X1 - span.X0 - x) * uint(span.W1);

        if (den == 0U)
            return 0;
        else if (span.X1 - span.X0 <= 4096 && (uint(span.W0) | uint(span.W1)) <= 0xFFFFU)
            return int(DivB(uint(x) * uint(span.W0), numHi, numLo, den));
        else
            return int(Div64_32_32(numHi, numLo, den));
    }
    else
    {
        return 0;
    }
}

// Rasterise's work for one pixel of the polygon (RasteriseTile), its tile memory one pixel's worth.
// returns the tile color, 0 where Rasterise leaves the pixel out
uint RasterisePixel(ivec2 position)
{
    const uint polygonIdx = 0U;
    const int tileOffset = 0;
#ifdef OptFieldLoads
    int polyYTop = Polygons[polygonIdx].YTop;
    int polyYBot = Polygons[polygonIdx].YBot;
#else
    Polygon polygon = Polygons[polygonIdx];
#endif
)" + RasterisePixelBody + R"(

    return color;
}

)" + PlotTranslucentFunction + R"(

// DepthBlend's visit of the polygon at one pixel (ProcessCoarseMask), on the state the fetch gave.
// every continue there comes after prevIsShadowMask is set and keeps what the visit changed before
// it, so here it ends the loop of one and main writes the state back, not a discard
void BlendVisit(uint tileColor, inout uvec2 color, inout uvec2 depth, inout uvec2 attr, inout uint stencil,
    inout bool prevIsShadowMask)
{
    const uint polygonIdx = 0U;
    const uint pixelindex = 0U;
    for (int visit = 0; visit < 1; visit++)
    {)" + DepthBlendVisitBody + R"(
    }
}

void main()
{
    // Variant is only read in the vertex shader
    Polygons[0] = Polygon(vPolygonA.x, vPolygonA.y, vPolygonA.z, vPolygonA.w, vPolygonB.x, vPolygonB.y, vPolygonB.z, 0,
        vPolygonAttr, vPolygonLayer);
    ivec2 position = ivec2(gl_FragCoord.xy);
    uint tileColor = RasterisePixel(position);
    // DepthBlend skips a visit whose tile color is 0, which changes nothing
    if (tileColor == 0U)
        discard;

    uvec2 color = SporkColor.xy;
    uvec2 depth = SporkDepth.xy;
    uvec2 attr = SporkAttr.xy;
    uint stencil = SporkStencil.x & 0x3U;
    bool prevIsShadowMask = (SporkStencil.x & 0x4U) != 0U;
    BlendVisit(tileColor, color, depth, attr, stencil, prevIsShadowMask);
    SporkColor = uvec4(color, 0U, 0U);
    SporkDepth = uvec4(depth, 0U, 0U);
    SporkAttr = uvec4(attr, 0U, 0U);
    SporkStencil = uvec4(stencil | (prevIsShadowMask ? 0x4U : 0U), 0U, 0U, 0U);
}

)";

// GPU::SporkRowBin: for each X span, after InterpSpans, the x range of its row where BinnedPixel's
// two BinPolygon tests pass, lo | hi << 16 (lo > hi for none). a test's y part goes by the tile's
// rows, so it is the same along the row, and its x part passes from the tile holding minXL to the
// tile holding maxXR. tile widths are powers of two, so the first x of the one and the last of the
// other are minXL & -size and maxXR | (size - 1), exact for any int. the app repo's
// tools/rowbincheck checks this against BinPolygon
inline const std::string SporkRowBin = PolygonBuffer + XSpanSetupBuffer + R"(
layout (local_size_x = 32) in;

layout (binding = 0, rgba16ui) uniform readonly highp uimageBuffer SetupIndices;
layout (binding = 2, r32ui) uniform writeonly highp uimageBuffer SporkRowBins;
// the render's setup indices: the threads past them, from the dispatch's round up, do nothing
layout (location = 0) uniform int SporkRowBinCount;

// BinPolygon for the tiles size wide over rows top to bot: the first and last x where it passes.
// a copy of BinPolygonFunction's y part, so Compute's source stays the same: change both
ivec2 RowBinRange(Polygon polygon, int top, int bot, int size)
{
    if (polygon.YTop > bot || polygon.YBot <= top)
        return ivec2(1, 0);

    int polygonHeight = polygon.YBot - polygon.YTop;
    int spanTop = polygon.FirstXSpan + clamp(top - polygon.YTop, 0, max(polygonHeight-1, 0));
    int spanBot = polygon.FirstXSpan + clamp(bot - polygon.YTop, 0, max(polygonHeight-1, 0));

    int minXL;
    if (polygon.XMinY >= top && polygon.XMinY <= bot)
        minXL = polygon.XMin;
    else
        minXL = min(XSpanSetups[spanTop].X0, XSpanSetups[spanBot].X0);

    int maxXR;
    if (polygon.XMaxY >= top && polygon.XMaxY <= bot)
        maxXR = polygon.XMax;
    else
        maxXR = max(XSpanSetups[spanTop].X1, XSpanSetups[spanBot].X1) - 1;

    return ivec2(minXL & -size, maxXR | (size - 1));
}

void main()
{
    int idx = int(gl_GlobalInvocationID.x);
    if (idx >= SporkRowBinCount)
        return;
    Polygon polygon = Polygons[imageLoad(SetupIndices, idx).x];
    // the row the fragment shader reads this span for
    int y = polygon.YTop + idx - polygon.FirstXSpan;
    int coarseTop = (y / CoarseTileH) * CoarseTileH;
    int fineTop = coarseTop + ((y - coarseTop) / TileSize) * TileSize;
    ivec2 coarse = RowBinRange(polygon, coarseTop, coarseTop + CoarseTileH - 1, CoarseTileW);
    ivec2 fine = RowBinRange(polygon, fineTop, fineTop + TileSize - 1, TileSize);
    int lo = max(coarse.x, fine.x);
    int hi = min(coarse.y, fine.y);
    // clamped to the x a pixel can have, 0 to 0xFFFF, or 1 (lo 1, hi 0) when none passes
    uint range = 1U;
    if (lo <= hi && hi >= 0 && lo <= 0xFFFF)
        range = uint(max(lo, 0)) | (uint(min(hi, 0xFFFF)) << 16);
    imageStore(SporkRowBins, idx, uvec4(range));
}
)";

// in place of ResultBuffer in FinalPass, whose ResultValue reads are made texelFetches of these
// (MakeFinalFromTextures in GPU3D_Compute_Spork.cpp)
inline const char* const FinalFromTexturesHead = R"(
layout (binding = 0) uniform highp usampler2D ResultColorTex;
layout (binding = 1) uniform highp usampler2D ResultDepthTex;
layout (binding = 2) uniform highp usampler2D ResultAttrTex;
)";

// GPU::SporkGL 2: compares SporkGL's targets with what DepthBlend stored, word by word
inline const std::string SporkCheck =
    ResultBuffer + R"(

layout (local_size_x = 32) in;

layout (binding = 0) uniform highp usampler2D SporkColorTex;
layout (binding = 1) uniform highp usampler2D SporkDepthTex;
layout (binding = 2) uniform highp usampler2D SporkAttrTex;

// the mismatches of each word (color, depth and attr of the first layer, then of the second), the
// lowest pixel index with any, the mismatching pixels counted, then a slot for each of the first 8
// to get one: its pixel index, SporkGL's six words, DepthBlend's six words
layout (std430, binding = 4) buffer SporkCheckBuffer
{
    uint SporkCheckOut[8 + 8 * 13];
};

// a bit for each word compared, in that order
layout (location = 0) uniform uint SporkCheckWords;

void main()
{
    ivec2 pos = ivec2(gl_GlobalInvocationID.xy);
    uint offset = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * uint(ScreenWidth);
    uvec2 color = texelFetch(SporkColorTex, pos, 0).xy;
    uvec2 depth = texelFetch(SporkDepthTex, pos, 0).xy;
    uvec2 attr = texelFetch(SporkAttrTex, pos, 0).xy;
    uint got[6] = uint[6](color.x, depth.x, attr.x, color.y, depth.y, attr.y);
    uint want[6] = uint[6](ResultValue[ResultColorStart+offset], ResultValue[ResultDepthStart+offset],
        ResultValue[ResultAttrStart+offset], ResultValue[ResultColorStart+offset+uint(FramebufferStride)],
        ResultValue[ResultDepthStart+offset+uint(FramebufferStride)], ResultValue[ResultAttrStart+offset+uint(FramebufferStride)]);

    bool mismatch = false;
    for (int i = 0; i < 6; i++)
    {
        if ((SporkCheckWords & (1U << uint(i))) != 0U && got[i] != want[i])
        {
            atomicAdd(SporkCheckOut[i], 1U);
            mismatch = true;
        }
    }
    if (mismatch)
    {
        atomicMin(SporkCheckOut[6], offset);
        uint slot = atomicAdd(SporkCheckOut[7], 1U);
        if (slot < 8U)
        {
            uint base = 8U + slot * 13U;
            SporkCheckOut[base] = offset;
            for (int i = 0; i < 6; i++)
            {
                SporkCheckOut[base + 1U + uint(i)] = got[i];
                SporkCheckOut[base + 7U + uint(i)] = want[i];
            }
        }
    }
}

)";

}

}

#endif
