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

#ifndef GPU3D_COMPUTE_SHADERS
#define GPU3D_COMPUTE_SHADERS

#include <string>

namespace melonDS
{

namespace ComputeRendererShaders
{

// defines:
// InterpSpans
// BinCombined
// Rasterise
// DepthBlend
// ClearCoarseBinMask
// ClearIndirectWorkCount
// CalculateWorkOffsets
// SortWork
// FinalPass

// AntiAliasing
// EdgeMarking
// Fog

// ZBuffer
// WBuffer

// for Rasterise
// NoTexture
// UseTexture
// Decal
// Modulate
// Toon
// Highlight
// ShadowMask


/*
    Some notes on signed division:

    we want to avoid it, so we can avoid higher precision numbers
    in a few places.
    
    Fortunately all divisions *should* assuming I'm not mistaken
    have the same sign on the divisor and the dividend.

    Thus we apply:

    assuming n < 0 <=> d < 0
    n/d = abs(n)/abs(d)

*/

inline const std::string XSpanSetupBuffer{R"(

const uint XSpanSetup_Linear = 1U << 0;
const uint XSpanSetup_FillInside = 1U << 1;
const uint XSpanSetup_FillLeft = 1U << 2;
const uint XSpanSetup_FillRight = 1U << 3;

struct XSpanSetup
{
    int X0, X1;

    int InsideStart, InsideEnd, EdgeCovL, EdgeCovR;

    int XRecip;

    uint Flags;

    int Z0, Z1, W0, W1;
    int ColorR0, ColorG0, ColorB0;
    int ColorR1, ColorG1, ColorB1;
    int TexcoordU0, TexcoordV0;
    int TexcoordU1, TexcoordV1;

    int CovLInitial, CovRInitial;
};

#if defined(Rasterise)
int CalcYFactorX(XSpanSetup span, int x)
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
        else
            return int(Div64_32_32(numHi, numLo, den));
    }
    else
    {
        return 0;
    }
}
#endif

layout (std430, binding = 1) buffer XSpanSetupsBuffer
{
    XSpanSetup XSpanSetups[];
};

)"};

inline const std::string YSpanSetupBuffer{R"(

struct YSpanSetup
{
    // Attributes
    int Z0, Z1, W0, W1;
    int ColorR0, ColorG0, ColorB0;
    int ColorR1, ColorG1, ColorB1;
    int TexcoordU0, TexcoordV0;
    int TexcoordU1, TexcoordV1;

    // Interpolator
    int I0, I1;
    bool Linear;
    int IRecip;
    int W0n, W0d, W1d;

    // Slope
    int Increment;

    int X0, X1, Y0, Y1;
    int XMin, XMax;
    int DxInitial;

    int XCovIncr;

    bool IsDummy;
};

#if defined(InterpSpans)
int CalcYFactorY(YSpanSetup span, int i)
{
    /*
        maybe it would be better to do use a 32x32=64 multiplication?
    */
    uint numLo = uint(abs(i)) * uint(span.W0n);
    uint numHi = 0U;
    numHi |= numLo >> (32-YFactorShift);
    numLo <<= YFactorShift;

    uint den = uint(abs(i)) * uint(span.W0d) + uint(abs(span.I1 - span.I0 - i)) * uint(span.W1d);

    if (den == 0U)
    {
        return 0;
    }
    else
    {
        return int(Div64_32_32(numHi, numLo, den));
    }
}

int CalculateDx(int y, YSpanSetup span)
{
    return span.DxInitial + (y - span.Y0) * span.Increment;
}

int CalculateX(int dx, YSpanSetup span)
{
    int x = span.X0;
    if (span.X1 < span.X0)
        x -= dx >> 18;
    else
        x += dx >> 18;
    return clamp(x, span.XMin, span.XMax);
}

void EdgeParams_XMajor(bool side, int dx, YSpanSetup span, out int edgelen, out int edgecov)
{
    bool negative = span.X1 < span.X0;
    int len;
    if (side != negative)
        len = (dx >> 18) - ((dx-span.Increment) >> 18);
    else
        len = ((dx+span.Increment) >> 18) - (dx >> 18);
    edgelen = len;

    int xlen = span.XMax + 1 - span.XMin;
    int startx = dx >> 18;
    if (negative) startx = xlen - startx;
    if (side) startx = startx - len + 1;

    uint r;
    int startcov = int(Div(uint(((startx << 10) + 0x1FF) * (span.Y1 - span.Y0)), uint(xlen), r));
    edgecov = (1<<31) | ((startcov & 0x3FF) << 12) | (span.XCovIncr & 0x3FF);
}

void EdgeParams_YMajor(bool side, int dx, YSpanSetup span, out int edgelen, out int edgecov)
{
    bool negative = span.X1 < span.X0;
    edgelen = 1;
    
    if (span.Increment == 0)
    {
        edgecov = 31;
    }
    else
    {
        int cov = ((dx >> 9) + (span.Increment >> 10)) >> 4;
        if ((cov >> 5) != (dx >> 18)) cov = 31;
        cov &= 0x1F;
        if (side == negative) cov = 0x1F - cov;

        edgecov = cov;
    }
}
#endif

layout (std430, binding = 2) buffer YSpanSetupsBuffer
{
    YSpanSetup YSpanSetups[];
};

)"};

// the polygon's fields, alone for SporkGL's fragment shader, which gets them as flat varyings
inline const std::string PolygonStruct{R"(
struct Polygon
{
    int FirstXSpan;
    int YTop, YBot;

    int XMin, XMax;
    int XMinY, XMaxY;

    int Variant;

    uint Attr;

    float TextureLayer;
};
)"};

inline const std::string PolygonBuffer = PolygonStruct + R"(
layout (std430, binding = 0) readonly buffer PolygonBuffer
{
    Polygon Polygons[];
};
)";

inline const std::string BinningBuffer{R"(

layout (std430, binding = 6) buffer BinResultBuffer
{
#ifdef VariantCountVec4
    uvec4 VariantWorkCount[MaxVariants];
#else
    uint VariantWorkCountFlat[MaxVariants*4];
#endif
    uint SortedWorkOffset[MaxVariants];
    // see BinResultHeader, VariantWorkCount's .y and .z are the split rasterise dispatch
    uint VariantWorkRealCount[MaxVariants];

    uvec4 SortWorkWorkCount;

    uint BinningMaskAndOffset[];
    //uint BinnedMaskCoarse[TilesPerLine*TileLines*CoarseBinStride];
    //uint BinnedMask[TilesPerLine*TileLines*BinStride];
    //uint WorkOffsets[TilesPerLine*TileLines*BinStride];
};

// VariantWorkCount[i]'s .x to .w, in either layout
#ifdef VariantCountVec4
#define VariantCountX(i) VariantWorkCount[i].x
#define VariantCountY(i) VariantWorkCount[i].y
#define VariantCountZ(i) VariantWorkCount[i].z
#define VariantCountW(i) VariantWorkCount[i].w
#else
#define VariantCountX(i) VariantWorkCountFlat[uint(i)*4u]
#define VariantCountY(i) VariantWorkCountFlat[uint(i)*4u + 1u]
#define VariantCountZ(i) VariantWorkCountFlat[uint(i)*4u + 2u]
#define VariantCountW(i) VariantWorkCountFlat[uint(i)*4u + 3u]
#endif

const int BinningCoarseMaskStart = 0;
const int BinningMaskStart = BinningCoarseMaskStart+TilesPerLine*TileLines*CoarseBinStride;
const int BinningWorkOffsetsStart = BinningMaskStart+TilesPerLine*TileLines*BinStride;

)"};

/*
    structure of each WorkDesc item:
        x:
            bits 0-10: polygon idx (0-11 with MaxPolygons 4096, PolyIdxBits)
            bits 11-31: tile idx (before sorting within variant after sorting within all tiles)
                        (12-31 with MaxPolygons 4096)
        y:
            bits 0-15: X position on screen
            bits 15-31: Y position on screen
*/
inline const std::string WorkDescBuffer{R"(
layout (std430, binding = 7) buffer WorkDescBuffer
{
    //uvec2 UnsortedWorkDescs[MaxWorkTiles];
    //uvec2 SortedWorkDescs[MaxWorkTiles];
    uvec2 WorkDescs[];
};

const uint WorkDescsUnsortedStart = 0u;
const uint WorkDescsSortedStart = WorkDescsUnsortedStart+uint(MaxWorkTiles);

)"};

/* The attribute bit packing is in docs/code-notes.md. */
// the attribute packing alone, which SporkGL's fragment shader has without the tile memory
inline const std::string TileAttrPacking{R"(#ifdef OptPackAttr
const uint TileColorMask = 0x1F3F3F3FU;

uint PackTileAttr(uint attr)
{
    return ((attr << 4) | (attr << 22) | (attr << 17)) & ~TileColorMask;
}

uint UnpackTileAttr(uint tile)
{
    tile &= ~TileColorMask;
    return ((tile >> 4) | (tile >> 22) | (tile >> 17)) & 0x1F0FU;
}
#endif

)"};

inline const std::string Tilebuffers{R"(
#ifdef OptOneTileBuffer
layout (std430, binding = 2) buffer ColorTileBuffer
{
    uint ColorDepthTiles[];
};
#define TileColor(i) ColorDepthTiles[uint(i)*2U]
#define TileDepth(i) ColorDepthTiles[uint(i)*2U+1U]
#else
layout (std430, binding = 2) buffer ColorTileBuffer
{
    uint ColorTiles[];
};
layout (std430, binding = 3) buffer DepthTileBuffer
{
    uint DepthTiles[];
};
#ifndef OptPackAttr
layout (std430, binding = 4) buffer AttrTileBuffer
{
    uint AttrTiles[];
};
#endif
#define TileColor(i) ColorTiles[i]
#define TileDepth(i) DepthTiles[i]
#endif

)" + TileAttrPacking};

inline const std::string ResultBuffer{R"(
layout (std430, binding = 5) buffer ResultBuffer
{
    uint ResultValue[];
};

const uint ResultColorStart = 0u;
const uint ResultDepthStart = ResultColorStart+uint(ScreenWidth)*uint(ScreenHeight)*2u;
const uint ResultAttrStart = ResultDepthStart+uint(ScreenWidth)*uint(ScreenHeight)*2u;
)"};

inline const char* const Common = R"(

const int CoarseTileCountX = 8;
const int CoarseTileW = (CoarseTileCountX * TileSize);
const int CoarseTileH = (CoarseTileCountY * TileSize);

const int FramebufferStride = ScreenWidth*ScreenHeight;
const int TilesPerLine = ScreenWidth/TileSize;
const int TileLines = ScreenHeight/TileSize;

// MaxPolygons is 4096 for WideMelon's wide list, else 2048; PolyIdxBits is 12 or 11.
const int BinStride = MaxPolygons/32;
const int CoarseBinStride = BinStride/32;
const uint PolyIdxMask = uint(MaxPolygons - 1);

const int MaxVariants = 256;

layout (std140, binding = 0) uniform MetaUniform
{
    uint NumPolygons;
    uint NumVariants;

    int AlphaRef;

    uint DispCnt;

    // r = Toon
    // g = Fog Density
    // b = Edge Color
    uvec4 ToonTable[34];

    uint ClearColor, ClearDepth, ClearAttr;

    uint FogOffset, FogShift, FogColor;

    ivec2 ClearBitmapOffset;
};

#ifdef InterpSpans
const int YFactorShift = 9;
#else
const int YFactorShift = 8;
#endif

#if defined(InterpSpans) || defined(Rasterise)
uint Umulh(uint a, uint b)
{
    uint lo, hi;
    umulExtended(a, b, hi, lo);
    return hi;
}

const uint startTable[256] = uint[256](
    254U, 252U, 250U, 248U, 246U, 244U, 242U, 240U, 238U, 236U, 234U, 233U, 231U, 229U, 227U, 225U, 224U, 222U, 220U, 218U, 217U, 215U, 213U, 212U, 210U, 208U, 207U, 205U, 203U, 202U, 200U, 199U, 197U, 195U, 194U, 192U, 191U, 189U, 188U, 186U, 185U, 183U, 182U, 180U, 179U, 178U, 176U, 175U, 173U, 172U, 170U, 169U, 168U, 166U, 165U, 164U, 162U, 161U, 160U, 158U, 
157U, 156U, 154U, 153U, 152U, 151U, 149U, 148U, 147U, 146U, 144U, 143U, 142U, 141U, 139U, 138U, 137U, 136U, 135U, 134U, 132U, 131U, 130U, 129U, 128U, 127U, 126U, 125U, 123U, 122U, 121U, 120U, 119U, 118U, 117U, 116U, 115U, 114U, 113U, 112U, 111U, 110U, 109U, 108U, 107U, 106U, 105U, 104U, 103U, 102U, 101U, 100U, 99U, 98U, 97U, 96U, 95U, 94U, 93U, 92U, 91U, 90U, 89U, 88U, 88U, 87U, 86U, 85U, 84U, 83U, 82U, 81U, 80U, 80U, 79U, 78U, 77U, 76U, 75U, 74U, 74U, 73U, 72U, 71U, 70U, 70U, 69U, 68U, 67U, 66U, 66U, 65U, 64U, 63U, 62U, 62U, 61U, 60U, 59U, 59U, 58U, 57U, 56U, 56U, 55U, 54U, 53U, 53U, 52U, 51U, 50U, 50U, 49U, 48U, 48U, 47U, 46U, 46U, 45U, 44U, 43U, 43U, 42U, 41U, 41U, 40U, 39U, 39U, 38U, 37U, 37U, 36U, 35U, 35U, 34U, 33U, 33U, 32U, 32U, 31U, 30U, 30U, 29U, 28U, 28U, 27U, 27U, 26U, 25U, 25U, 24U, 24U, 23U, 22U, 22U, 21U, 21U, 20U, 19U, 19U, 18U, 18U, 17U, 17U, 16U, 15U, 15U, 14U, 14U, 13U, 13U, 12U, 12U, 11U, 10U, 10U, 9U, 9U, 8U, 8U, 7U, 7U, 6U, 6U, 5U, 5U, 4U, 4U, 3U, 3U, 2U, 2U, 1U, 1U, 0U, 0U
);

uint Div(uint x, uint y, out uint r)
{
    // https://www.microsoft.com/en-us/research/publication/software-integer-division/
    uint k = uint(31 - findMSB(y));
    uint ty = (y << k) >> (32U - 9U);
    uint t = startTable[ty - 256U] + 256U;
    uint z = (t << (32U - 9U)) >> (32U - k - 1U);
    uint my = 0U - y;

    z += Umulh(z, my * z);
    z += Umulh(z, my * z);

    uint q = Umulh(x, z);
    r = x - y * q;
    if(r >= y)
    {
        r = r - y;
        q = q + 1U;
        if(r >= y)
        {
            r = r - y;
            q = q + 1U;
        }
    }

    return q;
}

uint Div64_32_32(uint numHi, uint numLo, uint den)
{
    // based on https://github.com/ridiculousfish/libdivide/blob/3bd34388573681ce563348cdf04fe15d24770d04/libdivide.h#L469
    // modified to work with half the size 64/32=32 instead of 128/64=64
    // for further details see https://ridiculousfish.com/blog/posts/labor-of-division-episode-iv.html

    // We work in base 2**16.
    // A uint32 holds a single digit (in the lower 16 bit). A uint32 holds two digits.
    // Our numerator is conceptually [num3, num2, num1, num0].
    // Our denominator is [den1, den0].
    const uint b = (1U << 16);

    // Determine the normalization factor. We multiply den by this, so that its leading digit is at
    // least half b. In binary this means just shifting left by the number of leading zeros, so that
    // there's a 1 in the MSB.
    // We also shift numer by the same amount. This cannot overflow because numHi < den.
    // The expression (-shift & 63) is the same as (64 - shift), except it avoids the UB of shifting
    // by 64. (it's also UB in GLSL!!!!)
    uint shift = uint(31 - findMSB(den));
    den <<= shift;
    numHi <<= shift;
    numHi |= (numLo >> (-shift & 31U)) & uint(-int(shift) >> 31);
    numLo <<= shift;

    // Extract the low digits of the numerator and both digits of the denominator.
    uint num1 = (numLo >> 16);
    uint num0 = (numLo & 0xFFFFU);
    uint den1 = (den >> 16);
    uint den0 = (den & 0xFFFFU);

    // We wish to compute q1 = [n3 n2 n1] / [d1 d0].
    // Estimate q1 as [n3 n2] / [d1], and then correct it.
    // Note while qhat may be 2 digits, q1 is always 1 digit.

    uint rhat;
    uint qhat = Div(numHi, den1, rhat);
    uint c1 = qhat * den0;
    uint c2 = rhat * b + num1;
    if (c1 > c2) qhat -= (c1 - c2 > den) ? 2U : 1U;
    uint q1 = qhat & 0xFFFFU;

    // Compute the true (partial) remainder.
    uint rem = numHi * b + num1 - q1 * den;

    // We wish to compute q0 = [rem1 rem0 n0] / [d1 d0].
    // Estimate q0 as [rem1 rem0] / [d1] and correct it.
    qhat = Div(rem, den1, rhat);
    c1 = qhat * den0;
    c2 = rhat * b + num0;
    if (c1 > c2) qhat -= (c1 - c2 > den) ? 2U : 1U;

    return bitfieldInsert(qhat, q1, 16, 16);
}

int InterpolateAttrPersp(int y0, int y1, int ifactor)
{
    if (y0 == y1)
        return y0;

    if (y0 < y1)
        return y0 + (((y1-y0) * ifactor) >> YFactorShift);
    else
        return y1 + (((y0-y1) * ((1<<YFactorShift)-ifactor)) >> YFactorShift);
}

int InterpolateAttrLinear(int y0, int y1, int i, int irecip, int idiff)
{
    if (y0 == y1)
        return y0;

#ifndef Rasterise
    irecip = abs(irecip);
#endif

    uint mulLo, mulHi, carry;
    if (y0 < y1)
    {
#ifndef Rasterise
        uint offset = uint(abs(i));
#else
        uint offset = uint(i);
#endif
        umulExtended(uint(y1-y0)*offset, uint(irecip), mulHi, mulLo);
        mulLo = uaddCarry(mulLo, 3U<<24, carry);
        mulHi += carry;
        return y0 + int((mulLo >> 30) | (mulHi << (32 - 30)));
        //return y0 + int(((int64_t(y1-y0) * int64_t(offset) * int64_t(irecip)) + int64_t(3<<24)) >> 30);
    }
    else
    {
#ifndef Rasterise
        uint offset = uint(abs(idiff-i));
#else
        uint offset = uint(idiff-i);
#endif
        umulExtended(uint(y0-y1)*offset, uint(irecip), mulHi, mulLo);
        mulLo = uaddCarry(mulLo, 3U<<24, carry);
        mulHi += carry;
        return y1 + int((mulLo >> 30) | (mulHi << (32 - 30)));
        //return y1 + int(((int64_t(y0-y1) * int64_t(offset) * int64_t(irecip)) + int64_t(3<<24)) >> 30);
    }
}

uint InterpolateZZBuffer(int z0, int z1, int i, int irecip, int idiff)
{
    if (z0 == z1)
        return uint(z0);

    uint base, disp, factor;
    if (z0 < z1)
    {
        base = uint(z0);
        disp = uint(z1 - z0);
        factor = uint(abs(i));
    }
    else
    {
        base = uint(z1);
        disp = uint(z0 - z1),
        factor = uint(abs(idiff - i));
    }

#ifdef InterpSpans
    int shiftl = 0;
    const int shiftr = 22;
    if (disp > 0x3FFu)
    {
        shiftl = findMSB(disp) - 9;
        disp >>= shiftl;
    }
#else
    disp >>= 9;
    const int shiftl = 0;
    const int shiftr = 13;
#endif
    uint mulLo, mulHi;

    umulExtended(disp * factor, uint(abs(irecip)) >> 8, mulHi, mulLo);

    return base + (((mulLo >> shiftr) | (mulHi << (32 - shiftr))) << shiftl);
/*
    int base, disp, factor;
    if (z0 < z1)
    {
        base = z0;
        disp = z1 - z0;
        factor = i;
    }
    else
    {
        base = z1;
        disp = z0 - z1,
        factor = idiff - i;
    }

#ifdef InterpSpans
    {
        int shift = 0;
        while (disp > 0x3FF)
        {
            disp >>= 1;
            shift++;
        }

        return base + int(((int64_t(disp) * int64_t(factor) * (int64_t(irecip) >> 8)) >> 22) << shift);
    }
#else
    {
        disp >>= 9;
        return base + int((int64_t(disp) * int64_t(factor) * (int64_t(irecip) >> 8)) >> 13);
    }
#endif*/
}

uint InterpolateZWBuffer(int z0, int z1, int ifactor)
{
    if (z0 == z1)
        return uint(z0);

#ifdef Rasterise
    // since the precision along x spans is only 8 bit the result will always fit in 32-bit
    if (z0 < z1)
    {
        return uint(z0) + uint(((z1-z0) * ifactor) >> YFactorShift);
    }
    else
    {
        return uint(z1) + uint(((z0-z1) * ((1<<YFactorShift)-ifactor)) >> YFactorShift);
    }
#else
    uint mulLo, mulHi;
    if (z0 < z1)
    {
        umulExtended(uint(z1-z0), uint(ifactor), mulHi, mulLo);
        // 64-bit shift
        return uint(z0) + ((mulLo >> YFactorShift) | (mulHi << (32-YFactorShift)));
    }
    else
    {
        umulExtended(uint(z0-z1), uint((1<<YFactorShift)-ifactor), mulHi, mulLo);
        return uint(z1) + ((mulLo >> YFactorShift) | (mulHi << (32-YFactorShift)));
    }
#endif
    /*if (z0 < z1)
    {
        return uint(z0) + uint((int64_t(z1-z0) * int64_t(ifactor)) >> YFactorShift);
    }
    else
    {
        return uint(z1) + uint((int64_t(z0-z1) * int64_t((1<<YFactorShift)-ifactor)) >> YFactorShift);
    }*/
}
#endif

)";

inline const char* const PreciseDepthZ = R"(
#if defined(InterpSpans) || defined(Rasterise)
uint InterpolateZPrecise(int z0, int z1, int i, int irecip, int idiff)
{
    if (z0 == z1)
        return uint(z0);

    uint base, disp, factor;
    if (z0 < z1)
    {
        base = uint(z0);
        disp = uint(z1 - z0);
        factor = uint(abs(i));
    }
    else
    {
        base = uint(z1);
        disp = uint(z0 - z1);
        factor = uint(abs(idiff - i));
    }
    // irecip is (1 << 30) / idiff, rounded down
    uint diff = uint(abs(idiff));
    uint recip = uint(abs(irecip));

    // disp * factor has up to 38 bits; times recip >> 30 it is under the quotient by at most product >> 30, plus one.
    uint pHi, pLo, mHi, mLo;
    umulExtended(disp, factor, pHi, pLo);
    umulExtended(pLo, recip, mHi, mLo);
    // the quotient is under disp, so wrapping in the high part's term doesn't change the sum
    uint q = ((mHi << 2) | (mLo >> 30)) + ((pHi * recip) << 2);
    // which leaves a remainder under 258 * diff, and the same step on it one under 2 * diff
    uint r = pLo - q * diff;
    umulExtended(r, recip, mHi, mLo);
    uint q2 = (mHi << 2) | (mLo >> 30);
    q += q2;
    r -= q2 * diff;
    if (r >= diff)
        q++;

    return base + q;
}
#define InterpolateZZBuffer InterpolateZPrecise
#endif
)";

inline const std::string InterpSpans = 
    PolygonBuffer +
    XSpanSetupBuffer +
    YSpanSetupBuffer + R"(
layout (local_size_x = 32) in;

#ifdef SetupIndicesSSBO
// debug.melonade.computessbo: a storage buffer, two words a setup index.
layout (std430, binding = 3) readonly buffer SetupIndicesBuffer
{
    uint SetupIndicesPacked[];
};
#else
layout (binding = 0, rgba16ui) uniform readonly highp uimageBuffer SetupIndices;
#endif

void main()
{
#ifdef SetupIndicesSSBO
    uint setupLo = SetupIndicesPacked[gl_GlobalInvocationID.x * 2U];
    uint setupHi = SetupIndicesPacked[gl_GlobalInvocationID.x * 2U + 1U];
    uvec4 setup = uvec4(setupLo & 0xFFFFU, setupLo >> 16, setupHi & 0xFFFFU, setupHi >> 16);
#else
    uvec4 setup = imageLoad(SetupIndices, int(gl_GlobalInvocationID.x));
#endif

    YSpanSetup spanL = YSpanSetups[setup.y];
    YSpanSetup spanR = YSpanSetups[setup.z];
    
    XSpanSetup xspan;
    xspan.Flags = 0U;

    int y = int(setup.w);

    int dxl = CalculateDx(y, spanL);
    int dxr = CalculateDx(y, spanR);

    int xl = CalculateX(dxl, spanL);
    int xr = CalculateX(dxr, spanR);

    Polygon polygon = Polygons[setup.x];

    int edgeLenL, edgeLenR;

    if (xl > xr)
    {
        YSpanSetup tmpSpan = spanL;
        spanL = spanR;
        spanR = tmpSpan;

        int tmp = xl;
        xl = xr;
        xr = tmp;
    
        EdgeParams_YMajor(false, dxr, spanL, edgeLenL, xspan.EdgeCovL);
        EdgeParams_YMajor(true, dxl, spanR, edgeLenR, xspan.EdgeCovR);
    }
    else
    {
        // edges are the right way
        if (spanL.Increment > 0x40000)
            EdgeParams_XMajor(false, dxl, spanL, edgeLenL, xspan.EdgeCovL);
        else
            EdgeParams_YMajor(false, dxl, spanL, edgeLenL, xspan.EdgeCovL);
        if (spanR.Increment > 0x40000)
            EdgeParams_XMajor(true, dxr, spanR, edgeLenR, xspan.EdgeCovR);
        else
            EdgeParams_YMajor(true, dxr, spanR, edgeLenR, xspan.EdgeCovR);
    }

    xspan.CovLInitial = (xspan.EdgeCovL >> 12) & 0x3FF;
    if (xspan.CovLInitial == 0x3FF)
        xspan.CovLInitial = 0;
    xspan.CovRInitial = (xspan.EdgeCovR >> 12) & 0x3FF;
    if (xspan.CovRInitial == 0x3FF)
        xspan.CovRInitial = 0;

    xspan.X0 = xl;
    xspan.X1 = xr + 1;

    uint polyalpha = ((polygon.Attr >> 16) & 0x1FU);
    bool isWireframe = polyalpha == 0U;

    if (!isWireframe || (y == polygon.YTop || y == polygon.YBot - 1))
        xspan.Flags |= XSpanSetup_FillInside;

    xspan.InsideStart = xspan.X0 + edgeLenL;
    if (xspan.InsideStart > xspan.X1)
        xspan.InsideStart = xspan.X1;
    xspan.InsideEnd = xspan.X1 - edgeLenR;
    if (xspan.InsideEnd > xspan.X1)
        xspan.InsideEnd = xspan.X1;

    bool isShadowMask = ((polygon.Attr & 0x3F000030U) == 0x00000030U);
    bool fillAllEdges = polyalpha < 31U || (DispCnt & (3U<<4)) != 0U;

    if (fillAllEdges || spanL.X1 < spanL.X0 || spanL.Increment <= 0x40000)
        xspan.Flags |= XSpanSetup_FillLeft;
    if (fillAllEdges || (spanR.X1 >= spanR.X0 && spanR.Increment > 0x40000) || spanR.Increment == 0)
        xspan.Flags |= XSpanSetup_FillRight;

    if (spanL.I0 == spanL.I1)
    {
        xspan.TexcoordU0 = spanL.TexcoordU0;
        xspan.TexcoordV0 = spanL.TexcoordV0;
        xspan.ColorR0 = spanL.ColorR0;
        xspan.ColorG0 = spanL.ColorG0;
        xspan.ColorB0 = spanL.ColorB0;
        xspan.Z0 = spanL.Z0;
        xspan.W0 = spanL.W0;
    }
    else
    {
        int i = (spanL.Increment > 0x40000 ? xl : y) - spanL.I0;
        int ifactor = CalcYFactorY(spanL, i);
        int idiff = spanL.I1 - spanL.I0;

#ifdef ZBuffer
        xspan.Z0 = int(InterpolateZZBuffer(spanL.Z0, spanL.Z1, i, spanL.IRecip, idiff));
#endif
#ifdef WBuffer
        xspan.Z0 = int(InterpolateZWBuffer(spanL.Z0, spanL.Z1, ifactor));
#endif

        if (!spanL.Linear)
        {
            xspan.TexcoordU0 = InterpolateAttrPersp(spanL.TexcoordU0, spanL.TexcoordU1, ifactor);
            xspan.TexcoordV0 = InterpolateAttrPersp(spanL.TexcoordV0, spanL.TexcoordV1, ifactor);

            xspan.ColorR0 = InterpolateAttrPersp(spanL.ColorR0, spanL.ColorR1, ifactor);
            xspan.ColorG0 = InterpolateAttrPersp(spanL.ColorG0, spanL.ColorG1, ifactor);
            xspan.ColorB0 = InterpolateAttrPersp(spanL.ColorB0, spanL.ColorB1, ifactor);

            xspan.W0 = InterpolateAttrPersp(spanL.W0, spanL.W1, ifactor);
        }
        else
        {
            xspan.TexcoordU0 = InterpolateAttrLinear(spanL.TexcoordU0, spanL.TexcoordU1, i, spanL.IRecip, idiff);
            xspan.TexcoordV0 = InterpolateAttrLinear(spanL.TexcoordV0, spanL.TexcoordV1, i, spanL.IRecip, idiff);

            xspan.ColorR0 = InterpolateAttrLinear(spanL.ColorR0, spanL.ColorR1, i, spanL.IRecip, idiff);
            xspan.ColorG0 = InterpolateAttrLinear(spanL.ColorG0, spanL.ColorG1, i, spanL.IRecip, idiff);
            xspan.ColorB0 = InterpolateAttrLinear(spanL.ColorB0, spanL.ColorB1, i, spanL.IRecip, idiff);

            xspan.W0 = spanL.W0; // linear mode is only taken if W0 == W1
        }
    }

    if (spanR.I0 == spanR.I1)
    {
        xspan.TexcoordU1 = spanR.TexcoordU0;
        xspan.TexcoordV1 = spanR.TexcoordV0;
        xspan.ColorR1 = spanR.ColorR0;
        xspan.ColorG1 = spanR.ColorG0;
        xspan.ColorB1 = spanR.ColorB0;
        xspan.Z1 = spanR.Z0;
        xspan.W1 = spanR.W0;
    }
    else
    {
        int i = (spanR.Increment > 0x40000 ? xr : y) - spanR.I0;
        int ifactor = CalcYFactorY(spanR, i);
        int idiff = spanR.I1 - spanR.I0;

    #ifdef ZBuffer
            xspan.Z1 = int(InterpolateZZBuffer(spanR.Z0, spanR.Z1, i, spanR.IRecip, idiff));
    #endif
    #ifdef WBuffer
            xspan.Z1 = int(InterpolateZWBuffer(spanR.Z0, spanR.Z1, ifactor));
    #endif

        if (!spanR.Linear)
        {
            xspan.TexcoordU1 = InterpolateAttrPersp(spanR.TexcoordU0, spanR.TexcoordU1, ifactor);
            xspan.TexcoordV1 = InterpolateAttrPersp(spanR.TexcoordV0, spanR.TexcoordV1, ifactor);

            xspan.ColorR1 = InterpolateAttrPersp(spanR.ColorR0, spanR.ColorR1, ifactor);
            xspan.ColorG1 = InterpolateAttrPersp(spanR.ColorG0, spanR.ColorG1, ifactor);
            xspan.ColorB1 = InterpolateAttrPersp(spanR.ColorB0, spanR.ColorB1, ifactor);

            xspan.W1 = int(InterpolateAttrPersp(spanR.W0, spanR.W1, ifactor));
        }
        else
        {
            xspan.TexcoordU1 = InterpolateAttrLinear(spanR.TexcoordU0, spanR.TexcoordU1, i, spanR.IRecip, idiff);
            xspan.TexcoordV1 = InterpolateAttrLinear(spanR.TexcoordV0, spanR.TexcoordV1, i, spanR.IRecip, idiff);

            xspan.ColorR1 = InterpolateAttrLinear(spanR.ColorR0, spanR.ColorR1, i, spanR.IRecip, idiff);
            xspan.ColorG1 = InterpolateAttrLinear(spanR.ColorG0, spanR.ColorG1, i, spanR.IRecip, idiff);
            xspan.ColorB1 = InterpolateAttrLinear(spanR.ColorB0, spanR.ColorB1, i, spanR.IRecip, idiff);

            xspan.W1 = spanR.W0;
        }
    }

    if (xspan.W0 == xspan.W1 && ((xspan.W0 | xspan.W1) & 0x7F) == 0)
    {
        xspan.Flags |= XSpanSetup_Linear;
// a bit hacky, but when wbuffering we only need to calculate xrecip for linear spans
#ifdef ZBuffer
    }
    {
#endif
        uint r;
        xspan.XRecip = int(Div(1U<<30, uint(xspan.X1 - xspan.X0), r));
    }

    XSpanSetups[gl_GlobalInvocationID.x] = xspan;
}

)";

inline const std::string ClearIndirectWorkCount =
    BinningBuffer + R"(

layout (local_size_x = 32) in;

void main()
{
#ifdef VariantCountVec4
    VariantWorkCount[gl_GlobalInvocationID.x] = uvec4(1, 1, 0, 0);
#else
    VariantCountX(gl_GlobalInvocationID.x) = 1u;
    VariantCountY(gl_GlobalInvocationID.x) = 1u;
    VariantCountZ(gl_GlobalInvocationID.x) = 0u;
    VariantCountW(gl_GlobalInvocationID.x) = 0u;
#endif
}

)";

inline const std::string ClearCoarseBinMask =
    BinningBuffer + R"(
layout (local_size_x = ClearCoarseBinMaskLocalSize) in;

void main()
{
    for (int i = 0; i < CoarseBinStride; i++)
        BinningMaskAndOffset[BinningCoarseMaskStart + int(gl_GlobalInvocationID.x)*CoarseBinStride+i] = 0u;
}

)";

// A polygon's bin test for a tile; SporkGL runs the same test per pixel.
inline const std::string BinPolygonFunction{R"(
bool BinPolygon(Polygon polygon, ivec2 topLeft, ivec2 botRight)
{
    if (polygon.YTop > botRight.y || polygon.YBot <= topLeft.y)
        return false;

    int polygonHeight = polygon.YBot - polygon.YTop;

    /*
        All (good) polygons are convex. So the following holds true:

        Starting from the top most point where both edges originate
        the X coordinate of the left edge will stay the same or falls until
        the minimum X-axis coordinate is reached. Then it stays the same or
        rises until the point it meets with the right edge.

        The same applies to the right edge, except that it first may rise or stay equal and
        after the maximum point may only fall or stay the same.

        This means that for every tile which doesn't contain the point where the direction changes
        we can just get the maximum point by sampling the top most and bottom most coordinate
        within the tile.

        For a tile which is that the height of the direction change

        As a sidenote another consequence of this design decision is
        that malformed polygons aren't binned properly.

        As a note bottom Y is exclusive!
    */
    int polyInnerTopY = clamp(topLeft.y - polygon.YTop, 0, max(polygonHeight-1, 0));
    int polyInnerBotY = clamp(botRight.y - polygon.YTop, 0, max(polygonHeight-1, 0));

    XSpanSetup xspanTop = XSpanSetups[polygon.FirstXSpan + polyInnerTopY];
    XSpanSetup xspanBot = XSpanSetups[polygon.FirstXSpan + polyInnerBotY];

    int minXL;
    if (polygon.XMinY >= topLeft.y && polygon.XMinY <= botRight.y)
        minXL = polygon.XMin;
    else
        minXL = min(xspanTop.X0, xspanBot.X0);

    if (minXL > botRight.x)
        return false;

    int maxXR;
    if (polygon.XMaxY >= topLeft.y && polygon.XMaxY <= botRight.y)
        maxXR = polygon.XMax;
    else
        maxXR = max(xspanTop.X1, xspanBot.X1) - 1;

    if (maxXR < topLeft.x)
        return false;

    return true;
})"};

inline const std::string BinCombined =
    PolygonBuffer +
    BinningBuffer +
    XSpanSetupBuffer +
    WorkDescBuffer + R"(

layout (local_size_x = CoarseTileArea) in;
)" + BinPolygonFunction + R"(

#ifndef BinNoShared
shared uint mergedMaskShared;
#endif

void main()
{
    int groupIdx = int(gl_WorkGroupID.x);
    ivec2 coarseTile = ivec2(gl_WorkGroupID.yz);

#if defined(BinNoShared)
    // computebin 2 and 3: no shared coarse mask or barrier; the fine pass tests every polygon.
    int localIdx = int(gl_LocalInvocationIndex);
    int groupPolygons = clamp(int(NumPolygons) - groupIdx * 32, 0, 32);
    uint mergedMask = groupPolygons == 32 ? 0xFFFFFFFFU : ((1U << uint(groupPolygons)) - 1U);
    ivec2 coarseTopLeft = coarseTile * ivec2(CoarseTileW, CoarseTileH);
#else
#if 0
    int localIdx = int(gl_SubGroupInvocationARB);
#else
    int localIdx = int(gl_LocalInvocationIndex);

    if (localIdx == 0)
        mergedMaskShared = 0U;
    barrier();
#endif

    int polygonIdx = groupIdx * 32 + localIdx;

    ivec2 coarseTopLeft = coarseTile * ivec2(CoarseTileW, CoarseTileH);
    ivec2 coarseBotRight = coarseTopLeft + ivec2(CoarseTileW-1, CoarseTileH-1);

    bool binned = false;
#ifdef BinFirstPass32
    // computebin 1: only the first 32 invocations test a polygon, so the shift stays under 32.
    if (localIdx < 32 && uint(polygonIdx) < NumPolygons)
#else
    if (uint(polygonIdx) < NumPolygons)
#endif
    {
        Polygon polygon = Polygons[polygonIdx];
        binned = BinPolygon(polygon, coarseTopLeft, coarseBotRight);
    }

#if 0
    uint mergedMask = unpackUint2x32(ballotARB(binned)).x;
#else
    if (binned)
        atomicOr(mergedMaskShared, 1U << localIdx);
    barrier();
    uint mergedMask = mergedMaskShared;
#endif
#endif

    ivec2 fineTile = ivec2(localIdx & 0x7, localIdx >> 3);

    ivec2 fineTileTopLeft = coarseTopLeft + fineTile * ivec2(TileSize, TileSize);
    ivec2 fineTileBotRight = fineTileTopLeft + ivec2(TileSize-1, TileSize-1);

    uint binnedMask = 0U;
    while (mergedMask != 0U)
    {
        int bit = findLSB(mergedMask);
        mergedMask &= ~(1U << bit);

        int polygonIdx = groupIdx * 32 + bit;

        Polygon polygon = Polygons[polygonIdx];
        if (BinPolygon(polygon, fineTileTopLeft, fineTileBotRight))
            binnedMask |= 1U << bit;
    }

    int linearTile = fineTile.x + fineTile.y * TilesPerLine + coarseTile.x * CoarseTileCountX + coarseTile.y * TilesPerLine * CoarseTileCountY;

#ifndef FuseBin
    // Polygons past MaxWorkTiles are dropped before the masks are stored, so DepthBlend sees only written work.
    uint workOffset = 0U;
    if (binnedMask != 0U)
    {
        workOffset = atomicAdd(VariantCountW(0), uint(bitCount(binnedMask)));
        if (workOffset >= uint(MaxWorkTiles))
        {
            binnedMask = 0U;
        }
        else
        {
            uint keepCount = uint(MaxWorkTiles) - workOffset;
            while (uint(bitCount(binnedMask)) > keepCount)
                binnedMask &= ~(1U << findMSB(binnedMask));
        }
    }
#endif

    BinningMaskAndOffset[BinningMaskStart + linearTile * BinStride + groupIdx] = binnedMask;
    int coarseMaskIdx = linearTile * CoarseBinStride + (groupIdx >> 5);
    if (binnedMask != 0U)
        atomicOr(BinningMaskAndOffset[BinningCoarseMaskStart + coarseMaskIdx], 1U << (groupIdx & 0x1F));

#ifndef FuseBin
    if (binnedMask != 0U)
    {
        BinningMaskAndOffset[BinningWorkOffsetsStart + linearTile * BinStride + groupIdx] = workOffset;

#ifdef BinPlainPack
        // debug.melonade.computebin 3: the same bits with plain uint shifts and masks
        uint tilePositionCombined = (uint(fineTileTopLeft.x) & 0xFFFFU) | (uint(fineTileTopLeft.y) << 16);
#else
        uint tilePositionCombined = uint(bitfieldInsert(fineTileTopLeft.x, fineTileTopLeft.y, 16, 16));
#endif

        int idx = 0;
        while (binnedMask != 0U)
        {
            int bit = findLSB(binnedMask);
            binnedMask &= ~(1U << bit);

            int polygonIdx = groupIdx * 32 + bit;
            int variantIdx = Polygons[polygonIdx].Variant;

            int inVariantOffset = int(atomicAdd(VariantCountZ(variantIdx), 1u));
#ifdef BinPlainPack
            WorkDescs[WorkDescsUnsortedStart + workOffset + uint(idx)] = uvec2(tilePositionCombined, (uint(polygonIdx) & PolyIdxMask) | (uint(inVariantOffset) << PolyIdxBits));
#else
            WorkDescs[WorkDescsUnsortedStart + workOffset + uint(idx)] = uvec2(tilePositionCombined, uint(bitfieldInsert(polygonIdx, inVariantOffset, PolyIdxBits, 32 - PolyIdxBits)));
#endif

            idx++;
        }
    }
#endif
}

)";

inline const std::string CalcOffsets = 
    BinningBuffer + R"(

layout (local_size_x = 32) in;

void main()
{
#ifdef CalcAtomic

    if (gl_GlobalInvocationID.x < NumVariants)
    {
        if (gl_GlobalInvocationID.x == 0u)
        {
            // This shader is rare enough to host the work-count setup; binning wrote only the first MaxWorkTiles entries.
            SortWorkWorkCount = uvec4((min(VariantCountW(0), uint(MaxWorkTiles)) + 31u) / 32u, 1u, 1u, 0u);
        }
        uint realCount = VariantCountZ(gl_GlobalInvocationID.x);
        SortedWorkOffset[gl_GlobalInvocationID.x] = atomicAdd(VariantCountW(1), realCount);

        // The rasterise dispatch is (1, y, z) with y*z >= count, each under 65535; only .y and .z change.
        uint chunks = (realCount + 65534u) / 65535u;
        VariantWorkRealCount[gl_GlobalInvocationID.x] = realCount;
        VariantCountY(gl_GlobalInvocationID.x) = chunks;
        VariantCountZ(gl_GlobalInvocationID.x) = chunks == 0u ? 0u : (realCount + chunks - 1u) / chunks;
    }
#else
    // One invocation hands out sorted offsets as a running sum so no one overwrites a variant's .z early.
    if (gl_GlobalInvocationID.x == 0u)
    {
        // Binning wrote only the first MaxWorkTiles entries.
        SortWorkWorkCount = uvec4((min(VariantCountW(0), uint(MaxWorkTiles)) + 31u) / 32u, 1u, 1u, 0u);

        uint sum = 0u;
        for (uint i = 0u; i < NumVariants; i++)
        {
            uint realCount = VariantCountZ(i);
            SortedWorkOffset[i] = sum;
            sum += realCount;

            // The rasterise dispatch is (1, y, z) with y*z >= count, each under 65535, split evenly.
            uint chunks = (realCount + 65534u) / 65535u;
            VariantWorkRealCount[i] = realCount;
            VariantCountY(i) = chunks;
            VariantCountZ(i) = chunks == 0u ? 0u : (realCount + chunks - 1u) / chunks;
        }
        VariantCountW(1) = sum;
    }
#endif
}


)";

inline const std::string SortWork =
    PolygonBuffer +
    BinningBuffer +
    WorkDescBuffer + R"(

layout (local_size_x = 32) in;

void main()
{
    // Binning dropped work past MaxWorkTiles; the direct dispatch strides over what is left.
    uint count = min(VariantCountW(0), uint(MaxWorkTiles));
    uint stride = gl_NumWorkGroups.x * 32u;
    for (uint workIdx = gl_GlobalInvocationID.x; workIdx < count; workIdx += stride)
    {
        uvec2 workDesc = WorkDescs[WorkDescsUnsortedStart + workIdx];
        int inVariantOffset = int(bitfieldExtract(workDesc.y, PolyIdxBits, 32 - PolyIdxBits));
        int polygonIdx = int(bitfieldExtract(workDesc.y, 0, PolyIdxBits));
        int variantIdx = Polygons[polygonIdx].Variant;

        int sortedIndex = int(SortedWorkOffset[variantIdx]) + inVariantOffset;
        WorkDescs[WorkDescsSortedStart + uint(sortedIndex)] = uvec2(workDesc.x, bitfieldInsert(workDesc.y, workIdx, PolyIdxBits, 32 - PolyIdxBits));
    }
}

)";

// RasteriseTile's per-pixel work, from coverage test to tile memory stores; SporkGL runs the same text.
inline const std::string RasterisePixelBody{R"(
    uint color = 0U;
#ifdef OptFieldLoads
    if (position.y >= polyYTop && position.y < polyYBot)
    {
        int polyFirstXSpan = Polygons[polygonIdx].FirstXSpan;
        int xspanIdx = polyFirstXSpan + (position.y - polyYTop);
        int spanX0 = XSpanSetups[xspanIdx].X0;
        int spanX1 = XSpanSetups[xspanIdx].X1;
        int spanInsideStart = XSpanSetups[xspanIdx].InsideStart;
        int spanInsideEnd = XSpanSetups[xspanIdx].InsideEnd;
        uint spanFlags = XSpanSetups[xspanIdx].Flags;

        bool insideLeftEdge = position.x < spanInsideStart;
        bool insideRightEdge = position.x >= spanInsideEnd;
        bool insidePolygonInside = !insideLeftEdge && !insideRightEdge;

        if (position.x >= spanX0 && position.x < spanX1
            && ((insideLeftEdge && (spanFlags & XSpanSetup_FillLeft) != 0U)
                || (insideRightEdge && (spanFlags & XSpanSetup_FillRight) != 0U)
                || (insidePolygonInside && (spanFlags & XSpanSetup_FillInside) != 0U)))
        {
#ifdef SporkBinAfterCover
            // SporkGL: the bin test, only for covered pixels; 0 means a pixel left out.
            if (!BinnedPixel(position, polygonIdx))
                return 0U;
#endif
            // XMin to Variant aren't used here
            Polygon polygon = Polygon(polyFirstXSpan, polyYTop, polyYBot, 0, 0, 0, 0, 0,
                Polygons[polygonIdx].Attr, Polygons[polygonIdx].TextureLayer);

            XSpanSetup xspan;
            xspan.X0 = spanX0;
            xspan.X1 = spanX1;
            xspan.InsideStart = spanInsideStart;
            xspan.InsideEnd = spanInsideEnd;
            xspan.EdgeCovL = XSpanSetups[xspanIdx].EdgeCovL;
            xspan.EdgeCovR = XSpanSetups[xspanIdx].EdgeCovR;
            xspan.XRecip = XSpanSetups[xspanIdx].XRecip;
            xspan.Flags = spanFlags;
            xspan.Z0 = XSpanSetups[xspanIdx].Z0;
            xspan.Z1 = XSpanSetups[xspanIdx].Z1;
            xspan.W0 = XSpanSetups[xspanIdx].W0;
            xspan.W1 = XSpanSetups[xspanIdx].W1;
            xspan.ColorR0 = XSpanSetups[xspanIdx].ColorR0;
            xspan.ColorG0 = XSpanSetups[xspanIdx].ColorG0;
            xspan.ColorB0 = XSpanSetups[xspanIdx].ColorB0;
            xspan.ColorR1 = XSpanSetups[xspanIdx].ColorR1;
            xspan.ColorG1 = XSpanSetups[xspanIdx].ColorG1;
            xspan.ColorB1 = XSpanSetups[xspanIdx].ColorB1;
            xspan.TexcoordU0 = XSpanSetups[xspanIdx].TexcoordU0;
            xspan.TexcoordV0 = XSpanSetups[xspanIdx].TexcoordV0;
            xspan.TexcoordU1 = XSpanSetups[xspanIdx].TexcoordU1;
            xspan.TexcoordV1 = XSpanSetups[xspanIdx].TexcoordV1;
            xspan.CovLInitial = XSpanSetups[xspanIdx].CovLInitial;
            xspan.CovRInitial = XSpanSetups[xspanIdx].CovRInitial;
#else
    if (position.y >= polygon.YTop && position.y < polygon.YBot)
    {
        XSpanSetup xspan = XSpanSetups[polygon.FirstXSpan + (position.y - polygon.YTop)];

        bool insideLeftEdge = position.x < xspan.InsideStart;
        bool insideRightEdge = position.x >= xspan.InsideEnd;
        bool insidePolygonInside = !insideLeftEdge && !insideRightEdge;

        if (position.x >= xspan.X0 && position.x < xspan.X1
            && ((insideLeftEdge && (xspan.Flags & XSpanSetup_FillLeft) != 0U)
                || (insideRightEdge && (xspan.Flags & XSpanSetup_FillRight) != 0U)
                || (insidePolygonInside && (xspan.Flags & XSpanSetup_FillInside) != 0U)))
        {
#ifdef SporkBinAfterCover
            if (!BinnedPixel(position, polygonIdx))
                return 0U;
#endif
#endif
            uint attr = 0U;
            if (position.y == polygon.YTop)
                attr |= 0x4U;
            else if (position.y == polygon.YBot - 1)
                attr |= 0x8U;

            if (insideLeftEdge)
            {
                attr |= 0x1U;

                int cov = xspan.EdgeCovL;
                if (cov < 0)
                {
                    int xcov = xspan.CovLInitial + (xspan.EdgeCovL & 0x3FF) * (position.x - xspan.X0);
                    cov = min(xcov >> 5, 31);
                }

                attr |= uint(cov) << 8;
            }
            else if (insideRightEdge)
            {
                attr |= 0x2U;

                int cov = xspan.EdgeCovR;
                if (cov < 0)
                {
                    int xcov = xspan.CovRInitial + (xspan.EdgeCovR & 0x3FF) * (position.x - xspan.InsideEnd);
                    cov = max(0x1F - (xcov >> 5), 0);
                }

                attr |= uint(cov) << 8;
            }

            uint z;
            int u, v, vr, vg, vb;

// a covered pixel has X0 <= x < X1, so X0 is never X1 here
#ifndef OptSmall
            if (xspan.X0 == xspan.X1)
            {
                z = uint(xspan.Z0);
                u = xspan.TexcoordU0;
                v = xspan.TexcoordV0;
                vr = xspan.ColorR0;
                vg = xspan.ColorG0;
                vb = xspan.ColorB0;
            }
            else
#endif
            {
#if defined(OptLinearNoDivide) && defined(ZBuffer)
                // Z-buffering uses the factor only for a perspective span's attributes, so a linear one skips the divide.
                int ifactor = 0;
                if ((xspan.Flags & XSpanSetup_Linear) == 0U)
#ifdef SporkDivB
                    // SporkGL: the divide of CalcYFactorXB (DivB), equal to CalcYFactorX's on its range
                    ifactor = CalcYFactorXB(xspan, position.x);
#else
                    ifactor = CalcYFactorX(xspan, position.x);
#endif
#else
#ifdef SporkDivB
                int ifactor = CalcYFactorXB(xspan, position.x);
#else
                int ifactor = CalcYFactorX(xspan, position.x);
#endif
#endif
                int idiff = xspan.X1 - xspan.X0;
                int i = position.x - xspan.X0;

#ifdef ZBuffer
                z = InterpolateZZBuffer(xspan.Z0, xspan.Z1, i, xspan.XRecip, idiff);
#endif
#ifdef WBuffer
                z = InterpolateZWBuffer(xspan.Z0, xspan.Z1, ifactor);
#endif
                if ((xspan.Flags & XSpanSetup_Linear) == 0U)
                {
                    u = InterpolateAttrPersp(xspan.TexcoordU0, xspan.TexcoordU1, ifactor);
                    v = InterpolateAttrPersp(xspan.TexcoordV0, xspan.TexcoordV1, ifactor);

                    vr = InterpolateAttrPersp(xspan.ColorR0, xspan.ColorR1, ifactor);
                    vg = InterpolateAttrPersp(xspan.ColorG0, xspan.ColorG1, ifactor);
                    vb = InterpolateAttrPersp(xspan.ColorB0, xspan.ColorB1, ifactor);
                }
                else
                {
                    u = InterpolateAttrLinear(xspan.TexcoordU0, xspan.TexcoordU1, i, xspan.XRecip, idiff);
                    v = InterpolateAttrLinear(xspan.TexcoordV0, xspan.TexcoordV1, i, xspan.XRecip, idiff);

                    vr = InterpolateAttrLinear(xspan.ColorR0, xspan.ColorR1, i, xspan.XRecip, idiff);
                    vg = InterpolateAttrLinear(xspan.ColorG0, xspan.ColorG1, i, xspan.XRecip, idiff);
                    vb = InterpolateAttrLinear(xspan.ColorB0, xspan.ColorB1, i, xspan.XRecip, idiff);
                }
            }

#ifndef ShadowMask
            // toon and highlight look the 6 bit red up in the toon table, so they keep the
            // hardware's steps
#if !defined(Toon) && !defined(Highlight)
            if (ColorDither != 0U)
            {
                int threshold = DitherThresholds[((position.y & 3) << 2) | (position.x & 3)];
                vr = DitherColor(vr, threshold);
                vg = DitherColor(vg, threshold);
                vb = DitherColor(vb, threshold);
            }
            else
#endif
            {
                vr >>= 3;
                vg >>= 3;
                vb >>= 3;
            }

            uint r, g, b, a;
            uint polyalpha = bitfieldExtract(polygon.Attr, 16, 5);

#ifdef Toon
            uint tooncolor = ToonTable[vr >> 1].r;
            vr = int(bitfieldExtract(tooncolor, 0, 8));
            vg = int(bitfieldExtract(tooncolor, 8, 8));
            vb = int(bitfieldExtract(tooncolor, 16, 8));
#endif
#ifdef Highlight
            vg = vr;
            vb = vr;
#endif

#ifdef NoTexture
            a = polyalpha;
#endif
            r = uint(vr);
            g = uint(vg);
            b = uint(vb);

#ifdef UseTexture
#ifdef OptSmall
            // InvTextureSize has the 1/16 in it; both are powers of two, so the product is exact.
            vec2 uvf = vec2(ivec2(u, v)) * InvTextureSize;
#else
            vec2 uvf = vec2(ivec2(u, v)) * vec2(1.0 / 16.0) * InvTextureSize;
#endif

#ifdef SporkTextureLod
            // SporkGL: a fragment shader has no derivatives here. one level and NEAREST: the same texel
#ifdef SporkBatchDraws
            uvec4 texcolor = SporkTexel(vec3(uvf, polygon.TextureLayer));
#else
            uvec4 texcolor = textureLod(CurrentTexture, vec3(uvf, polygon.TextureLayer), 0.0);
#endif
#else
            uvec4 texcolor = texture(CurrentTexture, vec3(uvf, polygon.TextureLayer));
#endif
#ifdef Decal
            if (texcolor.a == 31U)
            {
                r = texcolor.r;
                g = texcolor.g;
                b = texcolor.b;
            }
            else if (texcolor.a > 0U)
            {
                r = ((texcolor.r * texcolor.a) + (uint(vr) * (31U-texcolor.a))) >> 5;
                g = ((texcolor.g * texcolor.a) + (uint(vg) * (31U-texcolor.a))) >> 5;
                b = ((texcolor.b * texcolor.a) + (uint(vb) * (31U-texcolor.a))) >> 5;
            }
            a = polyalpha;
#endif
#if defined(Modulate) || defined(Toon) || defined(Highlight)
            r = ((texcolor.r+1U) * (uint(vr)+1U) - 1U) >> 6;
            g = ((texcolor.g+1U) * (uint(vg)+1U) - 1U) >> 6;
            b = ((texcolor.b+1U) * (uint(vb)+1U) - 1U) >> 6;
            a = ((texcolor.a+1U) * (polyalpha+1U) - 1U) >> 5;
#endif
#endif

#ifdef Highlight
            uint tooncolor = ToonTable[vr >> 1].r;

            r = min(r + bitfieldExtract(tooncolor, 0, 8), 63U);
            g = min(g + bitfieldExtract(tooncolor, 8, 8), 63U);
            b = min(b + bitfieldExtract(tooncolor, 16, 8), 63U);
#endif

            if (polyalpha == 0U)
                a = 31U;

            if (a > uint(AlphaRef))
            {
                color = r | (g << 8) | (b << 16) | (a << 24);
#ifdef OptPackAttr
                // Alpha is 1 to 31 here so the word is not 0; the color mask must not push a channel into the attributes.
                color = (color & TileColorMask) | PackTileAttr(attr);
#endif

                TileDepth(tileOffset) = z;
#ifndef OptPackAttr
                AttrTiles[tileOffset] = attr;
#endif
            }
#else
            color = 0xFFFFFFFFU; // doesn't really matter as long as it's not 0
            TileDepth(tileOffset) = z;
#endif
        }
    })"};

// the color dither, which SporkGL's fragment shader has too
inline const std::string DitherFunctions{R"(// the vertex colors are interpolated with 3 bits below the 6 the polygon gets, which the
const int DitherThresholds[16] = int[16](7, 3, 6, 2, 1, 5, 0, 4, 6, 2, 7, 3, 0, 4, 1, 5);

int DitherColor(int c, int threshold)
{
    return (max(c - 7, 0) + threshold) >> 3;
})"};

inline const std::string Rasterise =
    PolygonBuffer +
    WorkDescBuffer +
    XSpanSetupBuffer +
    BinningBuffer +
    Tilebuffers + R"(

layout (local_size_x = TileSize, local_size_y = TileSize) in;

layout (binding = 0) uniform usampler2DArray CurrentTexture;

layout (location = 0) uniform uint CurVariant;
layout (location = 1) uniform vec2 InvTextureSize;
// ComputeRenderer::SetColorDither, not hardware behaviour
layout (location = 2) uniform uint ColorDither;

)" + DitherFunctions + R"(

void RasteriseTile(uint workIdx)
{
    uvec2 workDesc = WorkDescs[WorkDescsSortedStart + SortedWorkOffset[CurVariant] + workIdx];
#ifdef OptFieldLoads
    // Read only the words the coverage test needs up front, the rest once covered.
    uint polygonIdx = bitfieldExtract(workDesc.y, 0, PolyIdxBits);
    int polyYTop = Polygons[polygonIdx].YTop;
    int polyYBot = Polygons[polygonIdx].YBot;
#else
    Polygon polygon = Polygons[bitfieldExtract(workDesc.y, 0, PolyIdxBits)];
#endif
    ivec2 position = ivec2(int(bitfieldExtract(workDesc.x, 0, 16)), int(bitfieldExtract(workDesc.x, 16, 16))) + ivec2(gl_LocalInvocationID.xy);
    int tileOffset = int(bitfieldExtract(workDesc.y, PolyIdxBits, 32 - PolyIdxBits)) * TileSize * TileSize + TileSize * int(gl_LocalInvocationID.y) + int(gl_LocalInvocationID.x);
)" + RasterisePixelBody + R"(

    TileColor(tileOffset) = color;
}

void main()
{
    // The last chunk of a Y/Z split can pass the end, so a group strides over what is left.
    uint workIdx = gl_WorkGroupID.y * gl_NumWorkGroups.z + gl_WorkGroupID.z;
    uint stride = gl_NumWorkGroups.y * gl_NumWorkGroups.z;
    uint count = VariantWorkRealCount[CurVariant];
    for (; workIdx < count; workIdx += stride)
        RasteriseTile(workIdx);
}

)";

// DepthBlend's visit of one polygon at one pixel; a continue ends it, so SporkGL runs it in a loop of one.
inline const std::string DepthBlendVisitBody{R"(
                uint polygonAttr = Polygons[polygonIdx].Attr;

                bool isShadowMask = ((polygonAttr & 0x3F000030U) == 0x00000030U);
                bool prevIsShadowMaskOld = prevIsShadowMask;
                prevIsShadowMask = isShadowMask;

                bool equalDepthTest = (polygonAttr & (1U << 14)) != 0U;

                uint tileDepth = TileDepth(pixelindex);
#ifndef OptPackAttr
                uint tileAttr = AttrTiles[pixelindex];
#endif

                uint dstattr = attr.x;

                if (!isShadowMask)
                {
                    bool isShadow = (polygonAttr & 0x30U) == 0x30U;

                    bool writeSecondLayer = false;

                    if (isShadow)
                    {
                        if (stencil == 0U)
                            continue;
                        if ((stencil & 1U) == 0U)
                            writeSecondLayer = true;
                        if ((stencil & 2U) == 0U)
                            dstattr &= ~0x3U;
                    }

                    uint dstDepth = writeSecondLayer ? depth.y : depth.x;
                    if (!(equalDepthTest
#ifdef WBuffer
                        ? dstDepth - tileDepth + 0xFFU <= 0x1FEU
#endif
#ifdef ZBuffer
                        ? dstDepth - tileDepth + 0x200U <= 0x400U
#endif
                        : tileDepth < dstDepth))
                    {
                        if ((dstattr & 0x3U) == 0U || writeSecondLayer)
                            continue;

                        writeSecondLayer = true;
                        dstattr = attr.y;
                        if (!(equalDepthTest
#ifdef WBuffer
                            ? depth.y - tileDepth + 0xFFU <= 0x1FEU
#endif
#ifdef ZBuffer
                            ? depth.y - tileDepth + 0x200U <= 0x400U
#endif
                            : tileDepth < depth.y))
                            continue;
                    }

                    uint srcAttr = (polygonAttr & 0x3F008000U);

                    uint srcA = tileColor & 0x1F000000U;
                    if (srcA == 0x1F000000U)
                    {
#ifdef OptPackAttr
                        // Only an opaque pixel's attributes are used; a shadow mask's 0xFFFFFFFF never gets here.
                        srcAttr |= UnpackTileAttr(tileColor);
                        tileColor &= TileColorMask;
#else
                        srcAttr |= tileAttr;
#endif

                        if (!writeSecondLayer)
                        {
                            if ((srcAttr & 0x3U) != 0U)
                            {
                                color.y = color.x;
                                depth.y = depth.x;
                                attr.y = attr.x;
                            }

                            color.x = tileColor;
                            depth.x = tileDepth;
                            attr.x = srcAttr;
                        }
                        else
                        {
                            color.y = tileColor;
                            depth.y = tileDepth;
                            attr.y = srcAttr;
                        }
                    }
                    else
                    {
                        bool writeDepth = (polygonAttr & (1U<<11)) != 0U;

                        if (!writeSecondLayer)
                        {
                            // blend into both layers
                            PlotTranslucent(color.x, depth.x, attr.x, isShadow, tileColor, srcA, tileDepth, srcAttr, writeDepth);
                        }
                        if (writeSecondLayer || (dstattr & 0x3U) != 0U)
                        {
                            PlotTranslucent(color.y, depth.y, attr.y, isShadow, tileColor, srcA, tileDepth, srcAttr, writeDepth);
                        }
                    }
                }
                else
                {
                    if (!prevIsShadowMaskOld)
                        stencil = 0U;

                    if (!(equalDepthTest
#ifdef WBuffer
                        ? depth.x - tileDepth + 0xFFU <= 0x1FEU
#endif
#ifdef ZBuffer
                        ? depth.x - tileDepth + 0x200U <= 0x400U
#endif
                        : tileDepth < depth.x))
                        stencil = 0x1U;

                    if ((dstattr & 0x3U) != 0U)
                    {
                        if (!(equalDepthTest
#ifdef WBuffer
                            ? depth.y - tileDepth + 0xFFU <= 0x1FEU
#endif
#ifdef ZBuffer
                            ? depth.y - tileDepth + 0x200U <= 0x400U
#endif
                            : tileDepth < depth.y))
                            stencil |= 0x2U;
                    }
                })"};

// a translucent pixel's blend into one layer, which SporkGL's fragment shader has too
inline const std::string PlotTranslucentFunction{R"(void PlotTranslucent(inout uint color, inout uint depth, inout uint attr, bool isShadow, uint tileColor, uint srcA, uint tileDepth, uint srcAttr, bool writeDepth)
{
    uint blendAttr = (srcAttr & 0xE0F0U) | ((srcAttr >> 8) & 0xFF0000U) | (1U<<22) | (attr & 0xFF001F0FU);

    if ((!isShadow || (attr & (1U<<22)) != 0U)
        ? (attr & 0x007F0000U) != (blendAttr & 0x007F0000U)
        : (attr & 0x3F000000U) != (srcAttr & 0x3F000000U))
    {
        // le blend
        if (writeDepth)
            depth = tileDepth;

        if ((attr & (1U<<15)) == 0U)
            blendAttr &= ~(1U<<15);
        attr = blendAttr;

        uint srcRB = tileColor & 0x3F003FU;
        uint srcG = tileColor & 0x003F00U;
        uint dstRB = color & 0x3F003FU;
        uint dstG = color & 0x003F00U;
        uint dstA = color & 0x1F000000U;

        uint alpha = (srcA >> 24) + 1U;
        if (dstA != 0U)
        {
            srcRB = ((srcRB * alpha) + (dstRB * (32U-alpha))) >> 5;
            srcG = ((srcG * alpha) + (dstG * (32U-alpha))) >> 5;
        }

        color = (srcRB & 0x3F003FU) | (srcG & 0x003F00U) | max(dstA, srcA);
    }
})"};

inline const std::string DepthBlend =
    PolygonBuffer +
    Tilebuffers +
    ResultBuffer +
    BinningBuffer + R"(

layout (binding = 0) uniform usampler2D ClearBitmapColor;
layout (binding = 1) uniform usampler2D ClearBitmapDepth;

layout (local_size_x = TileSize, local_size_y = TileSize) in;

)" + PlotTranslucentFunction + R"(

void ProcessCoarseMask(int linearTile, uint coarseMask, uint coarseOffset,
    inout uvec2 color, inout uvec2 depth, inout uvec2 attr, inout uint stencil,
    inout bool prevIsShadowMask)
{
    int tileInnerOffset = int(gl_LocalInvocationID.x) + int(gl_LocalInvocationID.y) * TileSize;

    while (coarseMask != 0U)
    {
        uint coarseBit = uint(findLSB(coarseMask));
        coarseMask &= ~(1U << coarseBit);

        uint tileOffset = uint(linearTile) * uint(BinStride) + coarseBit + coarseOffset;

        uint fineMask = BinningMaskAndOffset[BinningMaskStart + int(tileOffset)];
        uint workIdx = BinningMaskAndOffset[BinningWorkOffsetsStart + int(tileOffset)];

        while (fineMask != 0U)
        {
            uint fineIdx = uint(findLSB(fineMask));
            fineMask &= ~(1U << fineIdx);

            uint pixelindex = uint(tileInnerOffset) + workIdx * uint(TileSize) * uint(TileSize);
            uint tileColor = TileColor(pixelindex);
            workIdx++;

            uint polygonIdx = fineIdx + (coarseBit + coarseOffset) * 32U;

            if (tileColor != 0U)
            {)" + DepthBlendVisitBody + R"(
            }
        }
    }
}

void main()
{
    int linearTile = int(gl_WorkGroupID.x + (gl_WorkGroupID.y * uint(TilesPerLine)));

    uvec2 color, depth;
    uvec2 attr = uvec2(ClearAttr, 0U);
    if ((DispCnt & (1U<<14)) != 0U)
    {
        // Clear bitmap: tiled at native resolution, scrolled by ClearAttr2, wrapping at 256; depth texel is depth24 | fog<<24.
#ifdef ScreenScale
        const int scale = ScreenScale;
#else
        const int scale = ScreenHeight/192;
#endif
        ivec2 pos = (ivec2(gl_GlobalInvocationID.xy) / scale + ClearBitmapOffset) & 0xFF;
        color = uvec2(texelFetch(ClearBitmapColor, pos, 0).r, 0U);
        depth = uvec2(texelFetch(ClearBitmapDepth, pos, 0).r, 0U);
        attr.x = (attr.x & ~0x8000U) | ((depth.x >> 9) & 0x8000U);
        depth.x &= 0xFFFFFFU;
    }
    else
    {
        color = uvec2(ClearColor, 0U);
        depth = uvec2(ClearDepth, 0U);
    }
    uint stencil = 0U;
    bool prevIsShadowMask = false;

    // a coarse mask word for each 32 groups of 32 polygons, in order
    for (int i = 0; i < CoarseBinStride; i++)
    {
        uint coarseMask = BinningMaskAndOffset[BinningCoarseMaskStart + linearTile*CoarseBinStride + i];
        ProcessCoarseMask(linearTile, coarseMask, uint(i) * 32u, color, depth, attr, stencil, prevIsShadowMask);
    }

    int resultOffset = int(gl_GlobalInvocationID.x) + int(gl_GlobalInvocationID.y) * ScreenWidth;
#ifdef OptSecondLayer
    // The second layer's color is used only with anti-aliasing, its depth and attributes only with fog too.
    ResultValue[ResultColorStart+uint(resultOffset)] = color.x;
    ResultValue[ResultDepthStart+uint(resultOffset)] = depth.x;
    ResultValue[ResultAttrStart+uint(resultOffset)] = attr.x;
    if ((DispCnt & (1U<<4)) != 0U)
    {
        ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)] = color.y;
        if ((DispCnt & (1U<<7)) != 0U)
        {
            ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)] = depth.y;
            ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)] = attr.y;
        }
    }
#else
    ResultValue[ResultColorStart+uint(resultOffset)] = color.x;
    ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)] = color.y;
    ResultValue[ResultDepthStart+uint(resultOffset)] = depth.x;
    ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)] = depth.y;
    ResultValue[ResultAttrStart+uint(resultOffset)] = attr.x;
    ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)] = attr.y;
#endif
}

)";

/*
    computefuse prototype (docs/plan-compute-fused.md): one work group per tile walks the bin masks as DepthBlend
    does and runs Rasterise's per-pixel body inline, tile memory as a register (as SporkGL does).
    Program defines: FusedTile, Rasterise, ZBuffer or WBuffer, FuseUnits (16 or 32), FuseHighlight for highlight
    shading (else toon), FuseSwitch for the constant-index texture switch (else a dynamic sampler index).
    FuseBin is BinCombined with the FuseBin define: the masks only, no work count, cut or WorkDescs.
*/

// the switch form's texture read: a case with a constant index for each unit
inline const std::string FuseTexelFunction = [] {
    std::string s = "uvec4 FuseTexel(uint unit, vec3 coord)\n{\n    uvec4 texel;\n    switch (unit)\n    {\n";
    for (int i = 31; i > 0; i--)
        s += "#if FuseUnits > " + std::to_string(i) + "\n    case " + std::to_string(i) + "U: texel = texture(FuseTextures["
            + std::to_string(i) + "], coord); break;\n#endif\n";
    return s + "    default: texel = texture(FuseTextures[0], coord); break;\n    }\n    return texel;\n}\n";
}();

// One kind's Rasterise work at one pixel: RasteriseTile's preamble and RasterisePixelBody as they are; 0 where left out.
inline std::string FuseKindFunction(const char* name, int bit, const std::string& defines)
{
    return "#if (FuseKinds & " + std::to_string(bit) + ") != 0\n" + defines + "uint " + name + R"((uvec4 variant, ivec2 position, uint polygonIdx)
{
    const int tileOffset = 0;
    uint FuseUnit = variant.y;
    vec2 InvTextureSize = uintBitsToFloat(variant.zw);
#ifdef OptFieldLoads
    int polyYTop = Polygons[polygonIdx].YTop;
    int polyYBot = Polygons[polygonIdx].YBot;
#else
    Polygon polygon = Polygons[polygonIdx];
#endif
)" + RasterisePixelBody + R"(

    return color;
}
#undef NoTexture
#undef UseTexture
#undef Decal
#undef Modulate
#undef Toon
#undef Highlight
#undef ShadowMask
#endif
)";
}

inline const std::string FuseToonDefine = "#ifdef FuseHighlight\n#define Highlight\n#else\n#define Toon\n#endif\n";

inline const std::string FusedTile =
    PolygonBuffer +
    XSpanSetupBuffer +
    BinningBuffer +
    ResultBuffer +
    TileAttrPacking + R"(

layout (local_size_x = TileSize, local_size_y = TileSize) in;

// stencil (bits 0-1) and prevIsShadowMask (bit 2) from one chunk to the next
layout (std430, binding = 2) buffer FuseStateBuffer
{
    uint FuseState[];
};

// for each variant: its kind (SporkKindOf), its texture unit, InvTextureSize's bits. An SSBO: as a 256-entry UBO
// the Adreno 722 fails to encode the program ("relative address offset overflow")
layout (std430, binding = 3) readonly buffer FuseVariantBuffer
{
    uvec4 FuseVariants[MaxVariants];
};

layout (binding = 0) uniform usampler2DArray FuseTextures[FuseUnits];

// the chunk's polygons, [FuseFirst, FuseEnd)
layout (location = 0) uniform uint FuseFirst;
layout (location = 1) uniform uint FuseEnd;
layout (location = 2) uniform uint FuseFlags;
// ComputeRenderer::SetColorDither, not hardware behaviour
layout (location = 3) uniform uint ColorDither;

const uint FuseFlagFirst = 1U; // start from the clear values
const uint FuseFlagLast = 2U; // store as DepthBlend does

// the raster body's tile memory, one pixel's worth: what it stores, the visit reads
uint FuseTileDepth;
#define TileDepth(i) FuseTileDepth
#ifndef OptPackAttr
uint AttrTiles[1];
#endif

)" + DitherFunctions + "\n\n#ifdef FuseSwitch\n" + FuseTexelFunction + R"(#define texture(s, c) FuseTexel(FuseUnit, c)
#else
#define CurrentTexture FuseTextures[FuseUnit]
#endif
// the kind functions the program has (fallbacks b and c): 1 NoTexture, 2 NoTexture toon/highlight, 4 Decal,
// 8 Modulate, 16 UseTexture toon/highlight, 32 ShadowMask
#ifndef FuseKinds
#define FuseKinds 63
#endif

)" + FuseKindFunction("FuseNoTexture", 1, "#define NoTexture\n")
   + FuseKindFunction("FuseNoTextureToon", 2, "#define NoTexture\n" + FuseToonDefine)
   + FuseKindFunction("FuseTextureDecal", 4, "#define UseTexture\n#define Decal\n")
   + FuseKindFunction("FuseTextureModulate", 8, "#define UseTexture\n#define Modulate\n")
   + FuseKindFunction("FuseTextureToon", 16, "#define UseTexture\n" + FuseToonDefine)
   + FuseKindFunction("FuseShadowMask", 32, "#define ShadowMask\n") + R"(
#undef texture
#undef CurrentTexture

// SporkKindOf's numbers (GPU3D_Compute_Spork.cpp); toon and highlight share a function, the program has one of them
uint FuseRasterise(uvec4 variant, ivec2 position, uint polygonIdx)
{
    switch (variant.x)
    {
#if (FuseKinds & 1) != 0
    case 0U: return FuseNoTexture(variant, position, polygonIdx);
#endif
#if (FuseKinds & 2) != 0
    case 1U: case 2U: return FuseNoTextureToon(variant, position, polygonIdx);
#endif
#if (FuseKinds & 4) != 0
    case 3U: return FuseTextureDecal(variant, position, polygonIdx);
#endif
#if (FuseKinds & 8) != 0
    case 4U: return FuseTextureModulate(variant, position, polygonIdx);
#endif
#if (FuseKinds & 16) != 0
    case 5U: case 6U: return FuseTextureToon(variant, position, polygonIdx);
#endif
#if (FuseKinds & 32) != 0
    case 7U: return FuseShadowMask(variant, position, polygonIdx);
#endif
    }
    return 0U;
}

// the bits of the 32 indices from base that are in [first, end)
uint FuseBits(uint first, uint end, uint base)
{
    int lo = clamp(int(first) - int(base), 0, 32);
    int hi = clamp(int(end) - int(base), 0, 32);
    return hi > lo ? bitfieldInsert(0U, 0xFFFFFFFFU, lo, hi - lo) : 0U;
}

)" + PlotTranslucentFunction + R"(

// DepthBlend's ProcessCoarseMask with the tile memory reads replaced by FuseRasterise
void ProcessCoarseMask(int linearTile, uint coarseMask, uint coarseOffset,
    inout uvec2 color, inout uvec2 depth, inout uvec2 attr, inout uint stencil,
    inout bool prevIsShadowMask)
{
    ivec2 position = ivec2(gl_GlobalInvocationID.xy);
    const uint pixelindex = 0U;

    while (coarseMask != 0U)
    {
        uint coarseBit = uint(findLSB(coarseMask));
        coarseMask &= ~(1U << coarseBit);

        uint tileOffset = uint(linearTile) * uint(BinStride) + coarseBit + coarseOffset;

        uint fineMask = BinningMaskAndOffset[BinningMaskStart + int(tileOffset)] & FuseBits(FuseFirst, FuseEnd, (coarseBit + coarseOffset) * 32U);

        while (fineMask != 0U)
        {
            uint fineIdx = uint(findLSB(fineMask));
            fineMask &= ~(1U << fineIdx);

            uint polygonIdx = fineIdx + (coarseBit + coarseOffset) * 32U;
            // a local first: Mali rejects a readonly buffer's member as an argument
            uvec4 variant = FuseVariants[Polygons[polygonIdx].Variant];
            uint tileColor = FuseRasterise(variant, position, polygonIdx);

            if (tileColor != 0U)
            {)" + DepthBlendVisitBody + R"(
            }
        }
    }
}

void main()
{
    int linearTile = int(gl_WorkGroupID.x + (gl_WorkGroupID.y * uint(TilesPerLine)));
    int resultOffset = int(gl_GlobalInvocationID.x) + int(gl_GlobalInvocationID.y) * ScreenWidth;
    // the coarse mask bits (groups of 32 polygons) the chunk has
    uint coarseFirst = FuseFirst >> 5U, coarseEnd = (FuseEnd + 31U) >> 5U;

    uvec2 color, depth;
    uvec2 attr = uvec2(ClearAttr, 0U);
    uint stencil = 0U;
    bool prevIsShadowMask = false;
    if ((FuseFlags & FuseFlagFirst) != 0U)
    {
        color = uvec2(ClearColor, 0U);
        depth = uvec2(ClearDepth, 0U);
    }
    else
    {
        // a later chunk: a tile with none of its polygons stays as the chunk before stored it
        uint chunkMask = 0U;
        for (int i = 0; i < CoarseBinStride; i++)
            chunkMask |= BinningMaskAndOffset[BinningCoarseMaskStart + linearTile*CoarseBinStride + i] & FuseBits(coarseFirst, coarseEnd, uint(i) * 32u);
        if (chunkMask == 0U)
            return;

        color = uvec2(ResultValue[ResultColorStart+uint(resultOffset)], ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)]);
        depth = uvec2(ResultValue[ResultDepthStart+uint(resultOffset)], ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)]);
        attr = uvec2(ResultValue[ResultAttrStart+uint(resultOffset)], ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)]);
        uint state = FuseState[resultOffset];
        stencil = state & 0x3U;
        prevIsShadowMask = (state & 0x4U) != 0U;
    }

    // a coarse mask word for each 32 groups of 32 polygons, in order
    for (int i = 0; i < CoarseBinStride; i++)
    {
        uint coarseMask = BinningMaskAndOffset[BinningCoarseMaskStart + linearTile*CoarseBinStride + i] & FuseBits(coarseFirst, coarseEnd, uint(i) * 32u);
        ProcessCoarseMask(linearTile, coarseMask, uint(i) * 32u, color, depth, attr, stencil, prevIsShadowMask);
    }

    if ((FuseFlags & FuseFlagLast) == 0U)
    {
        // a chunk before the last stores all six words and the state for the next
        ResultValue[ResultColorStart+uint(resultOffset)] = color.x;
        ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)] = color.y;
        ResultValue[ResultDepthStart+uint(resultOffset)] = depth.x;
        ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)] = depth.y;
        ResultValue[ResultAttrStart+uint(resultOffset)] = attr.x;
        ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)] = attr.y;
        FuseState[resultOffset] = stencil | (prevIsShadowMask ? 0x4U : 0U);
        return;
    }
#ifdef OptSecondLayer
    // The second layer's color is used only with anti-aliasing, its depth and attributes only with fog too.
    ResultValue[ResultColorStart+uint(resultOffset)] = color.x;
    ResultValue[ResultDepthStart+uint(resultOffset)] = depth.x;
    ResultValue[ResultAttrStart+uint(resultOffset)] = attr.x;
    if ((DispCnt & (1U<<4)) != 0U)
    {
        ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)] = color.y;
        if ((DispCnt & (1U<<7)) != 0U)
        {
            ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)] = depth.y;
            ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)] = attr.y;
        }
    }
#else
    ResultValue[ResultColorStart+uint(resultOffset)] = color.x;
    ResultValue[ResultColorStart+uint(resultOffset)+uint(FramebufferStride)] = color.y;
    ResultValue[ResultDepthStart+uint(resultOffset)] = depth.x;
    ResultValue[ResultDepthStart+uint(resultOffset)+uint(FramebufferStride)] = depth.y;
    ResultValue[ResultAttrStart+uint(resultOffset)] = attr.x;
    ResultValue[ResultAttrStart+uint(resultOffset)+uint(FramebufferStride)] = attr.y;
#endif
}

)";

// computefuse check mode (GPU::ComputeFuse 2): SporkCheck's compare, the fused pass's words from binding 3
inline const std::string FuseCheck =
    ResultBuffer + R"(

layout (local_size_x = 32) in;

// what the fused pass stored, laid out as ResultValue
layout (std430, binding = 3) readonly buffer FuseCheckBuffer
{
    uint FuseValue[];
};

// Mismatch counts per word, the lowest bad pixel index, then slots for the first 8 mismatches.
layout (std430, binding = 4) buffer FuseCheckOutBuffer
{
    uint FuseCheckOut[8 + 8 * 13];
};

// a bit for each word compared, in that order
layout (location = 0) uniform uint FuseCheckWords;

void main()
{
    uint offset = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * uint(ScreenWidth);
    uint got[6] = uint[6](FuseValue[ResultColorStart+offset], FuseValue[ResultDepthStart+offset],
        FuseValue[ResultAttrStart+offset], FuseValue[ResultColorStart+offset+uint(FramebufferStride)],
        FuseValue[ResultDepthStart+offset+uint(FramebufferStride)], FuseValue[ResultAttrStart+offset+uint(FramebufferStride)]);
    uint want[6] = uint[6](ResultValue[ResultColorStart+offset], ResultValue[ResultDepthStart+offset],
        ResultValue[ResultAttrStart+offset], ResultValue[ResultColorStart+offset+uint(FramebufferStride)],
        ResultValue[ResultDepthStart+offset+uint(FramebufferStride)], ResultValue[ResultAttrStart+offset+uint(FramebufferStride)]);

    bool mismatch = false;
    for (int i = 0; i < 6; i++)
    {
        if ((FuseCheckWords & (1U << uint(i))) != 0U && got[i] != want[i])
        {
            atomicAdd(FuseCheckOut[i], 1U);
            mismatch = true;
        }
    }
    if (mismatch)
    {
        atomicMin(FuseCheckOut[6], offset);
        uint slot = atomicAdd(FuseCheckOut[7], 1U);
        if (slot < 8U)
        {
            uint base = 8U + slot * 13U;
            FuseCheckOut[base] = offset;
            for (int i = 0; i < 6; i++)
            {
                FuseCheckOut[base + 1U + uint(i)] = got[i];
                FuseCheckOut[base + 7U + uint(i)] = want[i];
            }
        }
    }
}

)";

inline const std::string FinalPass =
    ResultBuffer + R"(

layout (local_size_x = 32) in;

layout (binding = 0, rgba8) writeonly uniform image2D FinalFB; 
layout (binding = 1, rgba8ui) writeonly uniform uimage2D LowResFB; 

uint BlendFog(uint color, uint depth)
{
    uint densityid = 0U, densityfrac = 0U;

    if (depth >= FogOffset)
    {
        depth -= FogOffset;
        depth = (depth >> 2) << FogShift;

        densityid = depth >> 17;
        if (densityid >= 32U)
        {
            densityid = 32U;
            densityfrac = 0U;
        }
        else
        {
            densityfrac = depth & 0x1FFFFU;
        }
    }

    uint density =
        ((ToonTable[densityid].g * (0x20000U-densityfrac)) +
         (ToonTable[densityid+1U].g * densityfrac)) >> 17;
    density = min(density, 128U);

    uint colorRB = color & 0x3F003FU;
    uint colorGA = (color >> 8) & 0x3F003FU;

    uint fogRB = FogColor & 0x3F003FU;
    uint fogGA = (FogColor >> 8) & 0x1F003FU;

    uint finalColorRB = ((fogRB * density) + (colorRB * (128U-density))) >> 7;
    uint finalColorGA = ((fogGA * density) + (colorGA * (128U-density))) >> 7;

    finalColorRB &= 0x3F003FU;
    finalColorGA &= 0x1F003FU;

    return (DispCnt & (1U<<6)) != 0U
        ? (bitfieldInsert(color, finalColorGA >> 16, 24, 8))
        : (finalColorRB | (finalColorGA << 8));
}

void main()
{
    int srcX = int(gl_GlobalInvocationID.x);
    int resultOffset = int(srcX) + int(gl_GlobalInvocationID.y) * ScreenWidth;

    uvec2 color = uvec2(ResultValue[resultOffset+int(ResultColorStart)], ResultValue[resultOffset+FramebufferStride+int(ResultColorStart)]);
    uvec2 depth = uvec2(ResultValue[resultOffset+int(ResultDepthStart)], ResultValue[resultOffset+FramebufferStride+int(ResultDepthStart)]);
    uvec2 attr = uvec2(ResultValue[resultOffset+int(ResultAttrStart)], ResultValue[resultOffset+FramebufferStride+int(ResultAttrStart)]);

#ifdef EdgeMarking
    if ((attr.x & 0xFU) != 0U)
    {
        uvec4 otherAttr = uvec4(ClearAttr);
        uvec4 otherDepth = uvec4(ClearDepth);

        if (srcX > 0)
        {
            otherAttr.x = ResultValue[resultOffset-1+int(ResultAttrStart)];
            otherDepth.x = ResultValue[resultOffset-1+int(ResultDepthStart)];
        }
        if (uint(srcX) < uint(ScreenWidth)-1U)
        {
            otherAttr.y = ResultValue[resultOffset+1+int(ResultAttrStart)];
            otherDepth.y = ResultValue[resultOffset+1+int(ResultDepthStart)];
        }
        if (gl_GlobalInvocationID.y > 0U)
        {
            otherAttr.z = ResultValue[resultOffset-ScreenWidth+int(ResultAttrStart)];
            otherDepth.z = ResultValue[resultOffset-ScreenWidth+int(ResultDepthStart)];
        }
        if (gl_GlobalInvocationID.y < uint(ScreenHeight)-1U)
        {
            otherAttr.w = ResultValue[resultOffset+ScreenWidth+int(ResultAttrStart)];
            otherDepth.w = ResultValue[resultOffset+ScreenWidth+int(ResultDepthStart)];
        }

        uint polyId = bitfieldExtract(attr.x, 24, 6);
        uvec4 otherPolyId = bitfieldExtract(otherAttr, 24, 6);

        bvec4 polyIdMismatch = notEqual(uvec4(polyId), otherPolyId);
        bvec4 nearer = lessThan(uvec4(depth.x), otherDepth);

        if ((polyIdMismatch.x && nearer.x)
            || (polyIdMismatch.y && nearer.y)
            || (polyIdMismatch.z && nearer.z)
            || (polyIdMismatch.w && nearer.w))
        {
            color.x = ToonTable[polyId >> 3].b | (color.x & 0xFF000000U);
            attr.x = (attr.x & 0xFFFFE0FFU) | 0x00001000U;
        }
    }
#endif

#ifdef Fog
    if ((attr.x & (1U<<15)) != 0U)
    {
        color.x = BlendFog(color.x, depth.x);
    }

    if ((attr.x & 0xFU) != 0U && (attr.y & (1U<<15)) != 0U)
    {
        color.y = BlendFog(color.y, depth.y);
    }
#endif

#ifdef AntiAliasing
    // resolve anti-aliasing
    if ((attr.x & 0x3U) != 0U)
    {
        uint coverage = (attr.x >> 8) & 0x1FU;

        if (coverage != 0U)
        {
            uint topRB = color.x & 0x3F003FU;
            uint topG = color.x & 0x003F00U;
            uint topA = bitfieldExtract(color.x, 24, 5);

            uint botRB = color.y & 0x3F003FU;
            uint botG = color.y & 0x003F00U;
            uint botA = bitfieldExtract(color.y, 24, 5);

            coverage++;

            if (botA > 0U)
            {
                topRB = ((topRB * coverage) + (botRB * (32U-coverage))) >> 5;
                topG = ((topG * coverage) + (botG * (32U-coverage))) >> 5;

                topRB &= 0x3F003FU;
                topG &= 0x003F00U;
            }

            topA = ((topA * coverage) + (botA * (32U-coverage))) >> 5;

            color.x = topRB | topG | (topA << 24);
        }
        else
        {
            color.x = color.y;
        }
    }
#endif

//    if (bitfieldExtract(color.x, 24, 8) != 0U)
//        color.x |= 0x40000000U;
//    else
//        color.x = 0U;

    //if ((gl_GlobalInvocationID.y % 8) == 7 || (gl_GlobalInvocationID.y % 8) == 7)
    //    color.x = 0x1F00001FU | 0x40000000U;

    vec4 result = vec4(float(bitfieldExtract(color.x, 16, 8)), float(bitfieldExtract(color.x, 8, 8)), float(color.x & 0x3FU), float(bitfieldExtract(color.x, 24, 8)));
    result /= vec4(63.0, 63.0, 63.0, 31.0);
#ifdef WideOutputHeight
    // camera stage 2: the rows the tiles were rounded up by too
    if (gl_GlobalInvocationID.x < uint(WideOutputWidth) && gl_GlobalInvocationID.y < uint(WideOutputHeight))
#elif defined(WideOutputWidth)
    // WideMelon: the columns the tiles were rounded up by stay out of the output
    if (gl_GlobalInvocationID.x < uint(WideOutputWidth))
#endif
    imageStore(FinalFB, ivec2(gl_GlobalInvocationID.xy), result);

#ifdef WideOutputHeight
    // the middle 192 rows of a view with a margin, the centre 256 columns as below
    const int scale = ScreenScale;
    ivec2 lowresCoordinate = ivec2(gl_GlobalInvocationID.xy) / scale - ivec2(WideLowResOffset, WideLowResMargin);
    ivec2 lowresCoordinateRest = ivec2(gl_GlobalInvocationID.xy) % scale;
    if (lowresCoordinateRest == ivec2(0, 0) && lowresCoordinate.x >= 0 && lowresCoordinate.x < 256
        && lowresCoordinate.y >= 0 && lowresCoordinate.y < 192)
#elif defined(WideOutputWidth)
    // The game sees only the native 256, so capture and GetLine take the centre of a wide view.
    const int scale = ScreenHeight/192;
    ivec2 lowresCoordinate = ivec2(gl_GlobalInvocationID.xy) / scale - ivec2(WideLowResOffset, 0);
    ivec2 lowresCoordinateRest = ivec2(gl_GlobalInvocationID.xy) % scale;
    if (lowresCoordinateRest == ivec2(0, 0) && lowresCoordinate.x >= 0 && lowresCoordinate.x < 256)
#else
    // It's a division by constant, so using the builtin division is fine
    const int scale = ScreenWidth/256;
    ivec2 lowresCoordinate = ivec2(gl_GlobalInvocationID.xy) / scale;
    ivec2 lowresCoordinateRest = ivec2(gl_GlobalInvocationID.xy) % scale;
    if (lowresCoordinateRest == ivec2(0, 0))
#endif
    {
        uvec4 color8;
        color8.x = bitfieldExtract(color.x, 0, 8);
        color8.y = bitfieldExtract(color.x, 8, 8);
        color8.z = bitfieldExtract(color.x, 16, 8);
        color8.w = bitfieldExtract(color.x, 24, 8);
        imageStore(LowResFB, lowresCoordinate, color8);
    }
}

)";

// computecheck reads each setup index back both ways and the CPU compares them; compiled only while on.
inline const char* const CheckSetupIndices = R"(#version 320 es
precision highp int;

layout (local_size_x = 32) in;

layout (binding = 0, rgba16ui) uniform readonly highp uimageBuffer SetupIndices;
layout (binding = 7) uniform highp usamplerBuffer SetupIndicesTex;

layout (std430, binding = 0) writeonly buffer CheckOut
{
    uvec4 Fetched[];
};

layout (location = 0) uniform uint Count;

void main()
{
    uint i = gl_GlobalInvocationID.x;
    if (i < Count)
    {
        Fetched[i * 2U] = imageLoad(SetupIndices, int(i));
        Fetched[i * 2U + 1U] = texelFetch(SetupIndicesTex, int(i));
    }
}
)";

}

}

#endif