// The scene's fragment shader, with WBUFFER and EDGE_MARK from the file that includes it

#define RENDER_VARYING in
#include "Common.glsl"

// VkPipelineKey::NoDiscard
layout(constant_id = 2) const int uNoDiscard = 0;
// VkPipelineKey::TexPlane
layout(constant_id = 3) const int uTexPlane = 0;
// VkPipelineKey::AttrMask has VkAttrMask_Tag
layout(constant_id = 4) const int uTag = 0;
// VkPipelineKey::TexUpscaled
layout(constant_id = 5) const int uTexUpscaled = 0;

layout(location = 0) out vec4 oColor;
layout(location = 1) out vec4 oAttr;

int TexcoordWrap(int c, int maxc, int mode)
{
    if ((mode & (1<<0)) != 0)
    {
        if ((mode & (1<<2)) != 0 && (c & maxc) != 0)
            return (maxc-1) - (c & (maxc-1));
        else
            return (c & (maxc-1));
    }
    else
        return clamp(c, 0, maxc-1);
}

// A byte of texture memory, whose addresses wrap around at 512 KB as on the DS.
int TexByte(int addr)
{
    addr &= 0x7FFFF;
    return int(texelFetch(TexMem, ivec2(addr & 0x3FF, addr >> 10), 0).r);
}

// A word of palette memory, as color; past its 96 KB it's black, as OpenGL's drivers return there.
vec3 PalColor(int addr)
{
    if (addr >= 0xC000) return vec3(0.0);
    return texelFetch(TexPalMem, ivec2(addr & 0x3FF, addr >> 10), 0).rgb;
}

// Format 5: blocks of 4x4 texels with 2 bits each, and a palette word per block in texture slot 1.
vec4 TextureFetch_Compressed(int vramaddr, int paladdr, ivec2 st, int width)
{
    vramaddr += ((st.y & 0x3FC) * (width >> 2)) + (st.x & 0x3FC) + (st.y & 0x3);
    vramaddr &= 0x7FFFF;
    int val = (TexByte(vramaddr) >> (2 * (st.x & 0x3))) & 0x3;

    int slot1addr = 0x20000 + ((vramaddr & 0x1FFFC) >> 1);
    if (vramaddr >= 0x40000) slot1addr += 0x10000;

    int palinfo = TexByte(slot1addr) | (TexByte(slot1addr + 1) << 8);
    paladdr = (paladdr << 3) + ((palinfo & 0x3FFF) << 1);
    int mode = palinfo >> 14;

    if (val == 3 && mode < 2)
        return vec4(0.0);
    // odd modes blend the third color, and mode 3 the fourth too, from the first two
    if (val >= 2 && (mode & 1) != 0)
    {
        vec3 color0 = PalColor(paladdr);
        vec3 color1 = PalColor(paladdr + 1);
        if (mode == 1) return vec4((color0 + color1) / 2.0, 1.0);
        if (val == 2)  return vec4((color0*5.0 + color1*3.0) / 8.0, 1.0);
        return vec4((color0*3.0 + color1*5.0) / 8.0, 1.0);
    }
    return vec4(PalColor(paladdr + val), 1.0);
}

// The texel at position at of the heap, from its record; GLTexHeap's kinds are in A's low 3 bits.
vec4 HeapRecord(ivec2 at)
{
    ivec4 rec = ivec4(texelFetch(TexHeap, at, 0));
    int kind = rec.a & 0x7;
    if (kind == 2)
        return vec4(vec3(rec.rgb) / 31.0, float(rec.a >> 7));
    if (kind == 6)
        return vec4(0.0);

    int paladdr = rec.r | (rec.g << 8);
    vec3 color0 = PalColor(paladdr);
    if (kind == 0) return vec4(color0, rec.b > 0 ? 1.0 : 0.0);
    if (kind == 1) return vec4(color0, float(rec.b) / 31.0);
    vec3 color1 = PalColor(paladdr + 1);
    if (kind == 3) return vec4((color0 + color1) / 2.0, 1.0);
    if (kind == 4) return vec4((color0*5.0 + color1*3.0) / 8.0, 1.0);
    return vec4((color0*3.0 + color1*5.0) / 8.0, 1.0);
}

// VkTexelHeap's textures: the color plane has each texel's palette word.
vec4 HeapLookup(int word, int texel)
{
    texel += word & 0x3FFFFF;
    ivec2 at = ivec2(texel & 0x3FF, texel >> 10);
    if (uTexPlane == 0 && (word & 0x400000) == 0)
        return HeapRecord(at);
    vec4 color = texelFetch(TexColor, at, 0);
    if ((word & 0x800000) != 0)
        color.a = float(texelFetch(TexHeap, at, 0).b) / 31.0;
    return color;
}

// VkUpscaledTextures' textures, 4 times as wide and high as the DS's: in rows of 32 x 32 tiles, 128 of them across the image.
vec4 UpscaledLookup(vec2 texcoord)
{
    int attr = fPolygonAttr.z;
    int width = 32 << ((attr >> 4) & 0x7);
    int height = 32 << ((attr >> 7) & 0x7);
    // Interpolation can put a negative coordinate a bit below the border it is on, which floor would make the texel before, at the other side of a
    // repeated texture. Positive ones round to the same side as in TextureLookup.
    texcoord += vec2(lessThan(texcoord, vec2(0.0))) / 256.0;
    ivec2 st = ivec2(floor(texcoord * 4.0));
    st.x = TexcoordWrap(st.x, width, attr);
    st.y = TexcoordWrap(st.y, height, attr >> 1);

    int tile = fPolygonAttr.y + (st.y >> 5) * (width >> 5) + (st.x >> 5);
    ivec4 texel = ivec4(texelFetch(TexUpscaled, (ivec2(tile & 0x7F, tile >> 7) << 5) | (st & 0x1F), 0));
    // a color c of the DS is 2 * c + 1 here, or 0
    return vec4(vec3(max(texel.rgb - 1, 0)) / 62.0, float(texel.a) / 31.0);
}

vec4 TextureLookup(vec2 texcoord)
{
    // TexParam's high half, with the palette's address above it
    int attr = fPolygonAttr.z;
    int vramaddr = fPolygonAttr.y << 3;
    int paladdr = attr >> 16;
    float alpha0 = (attr & (1<<13)) != 0 ? 0.0 : 1.0;

    int width = 8 << ((attr >> 4) & 0x7);
    int height = 8 << ((attr >> 7) & 0x7);
    ivec2 st = ivec2(texcoord);
    st.x = TexcoordWrap(st.x, width, attr);
    st.y = TexcoordWrap(st.y, height, attr >> 1);
    int texel = (st.y * width) + st.x;

    if (uTexPlane != 0 || fPolygonAttr.y >= 0x40000000)
        return HeapLookup(fPolygonAttr.y, texel);

    int format = (attr >> 10) & 0x7;
    if (format == 5)
        return TextureFetch_Compressed(vramaddr, paladdr, st, width);
    if (format == 2)
    {
        int index = (TexByte(vramaddr + (texel >> 2)) >> (2 * (st.x & 3))) & 0x3;
        return vec4(PalColor((paladdr << 2) + index), index > 0 ? 1.0 : alpha0);
    }
    if (format == 3)
    {
        int index = (TexByte(vramaddr + (texel >> 1)) >> (4 * (st.x & 1))) & 0xF;
        return vec4(PalColor((paladdr << 3) + index), index > 0 ? 1.0 : alpha0);
    }
    if (format == 4)
    {
        int index = TexByte(vramaddr + texel);
        return vec4(PalColor((paladdr << 3) + index), index > 0 ? 1.0 : alpha0);
    }
    if (format == 1)
    {
        int data = TexByte(vramaddr + texel);
        int alpha = ((data & 0xE0) >> 3) + ((data & 0xE0) >> 6);
        return vec4(PalColor((paladdr << 3) + (data & 0x1F)), float(alpha) / 31.0);
    }
    if (format == 6)
    {
        int data = TexByte(vramaddr + texel);
        return vec4(PalColor((paladdr << 3) + (data & 0x07)), float(data >> 3) / 31.0);
    }
    // 7, direct color; format 0 never gets here
    int color = TexByte(vramaddr + (texel << 1)) | (TexByte(vramaddr + (texel << 1) + 1) << 8);
    return vec4(vec3(color & 0x1F, (color >> 5) & 0x1F, (color >> 10) & 0x1F) / 31.0, float(color >> 15));
}

// The clamp is for short lines, whose colors can go past the ends' values.
vec3 ToonColor(float shade)
{
    return uToonColors[clamp(int(shade * 31.0), 0, 31)].rgb;
}

vec4 FinalColor()
{
    vec4 col;
    vec4 vcol = fColor;
    int blendmode = (fPolygonAttr.x >> 4) & 0x3;

    if (blendmode == 2)
    {
        if ((uDispCnt & (1<<1)) == 0)
        {
            // toon
            vcol.rgb = ToonColor(vcol.r);
        }
        else
        {
            // highlight
            vcol.rgb = vcol.rrr;
        }
    }

    if ((((fPolygonAttr.z >> 10) & 0x7) == 0) || ((uDispCnt & (1<<0)) == 0))
    {
        // no texture
        col = vcol;
    }
    else
    {
        vec4 tcol = uTexUpscaled != 0 ? UpscaledLookup(fTexcoord) : TextureLookup(fTexcoord);

        if ((blendmode & 1) != 0)
        {
            // decal
            col.rgb = (tcol.rgb * tcol.a) + (vcol.rgb * (1.0-tcol.a));
            col.a = vcol.a;
        }
        else
        {
            // modulate
            col = vcol * tcol;
        }
    }

    if (blendmode == 2)
    {
        if ((uDispCnt & (1<<1)) != 0)
        {
            col.rgb = min(col.rgb + ToonColor(vcol.r), 1.0);
        }
    }

    // red and blue stay swapped, as the compositor expects
    return col.bgra;
}

#ifdef EDGE_MARK
bool OutsideEdge(vec3 edge)
{
    return dot(edge.xy, gl_FragCoord.xy) + edge.z < 0.0;
}

// 1 for a fragment whose center is outside its polygon's outline, or if it has none
float EdgeFlag()
{
    int count = int(fEdgeInfo >> 16);
    if (count == 0 || OutsideEdge(fEdges[0]) || OutsideEdge(fEdges[1]) || OutsideEdge(fEdges[2]) || OutsideEdge(fEdges[3]))
        return 1.0;
    int base = int(fEdgeInfo & 0xFFFFu);
    // a polygon has at most 10 edges; the limits keep wrong vertex data from hanging the GPU or reading past the buffer
    count = min(count, min(10, Edges.length() - base));
    for (int i = 4; i < count; i++)
        if (OutsideEdge(Edges[base + i].xyz))
            return 1.0;
    return 0.0;
}
#endif

// kVkVtxAttr's bits for the depth resolve: other camera, sun shadow, light texture, UI texture
float DepthTag()
{
    if ((fPolygonAttr.x & 0x2000) != 0) return 0.5;
    if ((fPolygonAttr.x & 0x400) != 0) return 0.125;
    if (((fPolygonAttr.x >> 30) & 1) != 0) return 1.0;
    return (fPolygonAttr.x & 0x1000) != 0 ? 0.25 : 0.0;
}

void main()
{
    oColor = vec4(0.0, 0.0, 0.0, 1.0);
    // a pipeline's write masks drop what its mode doesn't set
    oAttr = vec4(0.0);

    if (uRenderMode != kShadowMask)
    {
        vec4 col = FinalColor();
        if (uRenderMode == kOpaque)
        {
            // opaque pixels
            if (uNoDiscard == 0 && col.a < 30.5/31.0) discard;

            oAttr.r = float((fPolygonAttr.x >> 24) & 0x3F) / 63.0;
#ifdef EDGE_MARK
            // decoded by the edge pass
            oAttr.g = (EdgeFlag() * 2.0 + (uDepthBias != 0.0 ? 1.0 : 0.0)) / 3.0;
#endif
            oAttr.b = float((fPolygonAttr.x >> 15) & 0x1);
        }
        else
        {
            // translucent pixels
            if (col.a < 0.5/31.0) discard;
            if (col.a >= 30.5/31.0) discard;
        }

        if (uTag != 0)
            oAttr.a = DepthTag();
        oColor = col;
    }

#ifdef WBUFFER
    // Vulkan leaves a depth outside 0 to 1 undefined, where OpenGL clamps it
    gl_FragDepth = clamp(fZ, 0.0, 1.0);
#endif
}
