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

#ifndef GPU_OPENGL_SHADOW2DSHADERS_H
#define GPU_OPENGL_SHADOW2DSHADERS_H

// Only one .cpp may include this header: the strings have external linkage.
namespace melonDS
{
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
    int trim = (s6.z & 0x800u) != 0u ? 8 : 0;   // Shadow2D::Wide_TrimEdges
    bool wing = nx < trim || nx > 255 - trim;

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
            {
                int bx = nx, by = vcount;
                if ((bgcnt[bg] & 0x40u) != 0u)
                {
                    // mosaic: the block's first column and its line; the offset keeps % off negative columns
                    int block = int(s5.y & 0xFFu) + 1;
                    bx = nx - (nx + block * 1024) % block;
                    by = int(s5.z & 0xFFFFu);
                }
                pixel = TextBGPixel(bg, bx, by, unitB, dispcnt, bgcnt[bg], pos[bg]);
            }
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
    // unit B has no 3D, so its wings show the backdrop where no layer is
    bool own = Is2D(top) || Is2D(second) || Is2D(third) || (wing && unitB);
    oPlanes = uvec4(planes, (own ? 1u : 0u) | (repeat ? 2u : 0u));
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

}

#endif // GPU_OPENGL_SHADOW2DSHADERS_H
