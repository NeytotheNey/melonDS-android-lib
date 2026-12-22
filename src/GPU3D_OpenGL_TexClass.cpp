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

// GLRenderer's texture alpha classes, opaque texture scans and the texel heap glue

#include "GPU3D_OpenGL.h"

#include <string.h>
#include <algorithm>

#include "GPU.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_OpenGL_Internal.h"
#include "Platform.h"

namespace melonDS
{

// GLTransSkip bit 1: AlphaClass_* of each A3I5 or A5I3 texel byte; 31 passes the opaque discard, 1-30 the translucent draw, 0 neither.
struct TexelAlphaTables
{
    u8 Class[2][256];

    TexelAlphaTables()
    {
        for (int b = 0; b < 256; b++)
        {
            int a3i5 = ((b & 0xE0) >> 3) + ((b & 0xE0) >> 6);
            int a5i3 = (b & 0xF8) >> 3;
            int alpha[2] = { a3i5, a5i3 };
            for (int t = 0; t < 2; t++)
            {
                if (alpha[t] == 31)    Class[t][b] = 1; // AlphaClass_Full
                else if (alpha[t] > 0) Class[t][b] = 2; // AlphaClass_Partial
                else                   Class[t][b] = 0;
            }
        }
    }
};
static const TexelAlphaTables kTexelAlpha;

// Classes of a need-opaque polygon's texture, once a frame per texture; out-of-range reads get both classes.
u8 GLRenderer::TextureAlphaClass(const u8* vram, u32 texparam)
{
    u32 key = texparam & 0x1FF0FFFF; // address, size, format: wrap, flip and color 0 don't change it
    u32 slot = (key * 2654435761u) >> 20; // TexAlphaSlots = 4096, more than polygons, so never full
    while (TexAlphaStamp[slot] == TexAlphaFrame)
    {
        if (TexAlphaKey[slot] == key)
            return TexAlphaValue[slot];
        slot = (slot + 1) & (TexAlphaSlots - 1);
    }

    u32 format = (texparam >> 26) & 0x7;
    u32 addr = (texparam & 0xFFFF) << 3;
    u32 texels = (8u << ((texparam >> 20) & 0x7)) * (8u << ((texparam >> 23) & 0x7));

    u8 value = AlphaClass_Full | AlphaClass_Partial;
    u32 scanned = 0; // bytes read, for GLTRANS
    if ((format == 1 || format == 6) && addr + texels <= sizeof(GPU::VRAMFlat_Texture))
    {
        const u8* table = kTexelAlpha.Class[format == 6];
        const u8* p = vram + addr;
        value = 0;
        // in blocks, so it can stop once both are found
        for (u32 i = 0; i < texels && value != (AlphaClass_Full | AlphaClass_Partial); i += 256)
        {
            u32 end = std::min(i + 256, texels);
            u8 acc = 0;
            for (u32 j = i; j < end; j++)
                acc |= table[p[j]];
            value |= acc;
            scanned = end;
        }
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (TransStats)
    {
        TransStats->Sec.Textures += scanned > 0;
        TransStats->Sec.Texels += scanned;
    }
#else
    (void)scanned;
#endif

    TexAlphaStamp[slot] = TexAlphaFrame;
    TexAlphaKey[slot] = key;
    TexAlphaValue[slot] = value;
    return value;
}

// GLTransSkip bit 1: TransAlphaClass per polygon, deciding which draw passes by FinalColor and the texture's classes.
void GLRenderer::ClassifyTransAlpha(const GPU& gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    s64 start = TransStats ? GLStatsNowNs() : 0;
#endif
    if (++TexAlphaFrame == 0)
    {
        // the stamps wrapped: forget them all
        memset(TexAlphaStamp, 0, sizeof(TexAlphaStamp));
        TexAlphaFrame = 1;
    }

    bool texturing = (gpu.GPU3D.RenderDispCnt & (1<<0)) != 0;
    const u8* vram = gpu.VRAMFlat_Texture;

    for (int i = 0; i < NumFinalPolys; i++)
    {
        const Polygon* polygon = PolygonList[i].PolyData;
        u32 attr = polygon->Attr;
        if (polygon->IsShadowMask || !polygon->Translucent || (attr & 0x001F0000) != 0x001F0000)
        {
            TransAlphaClass[i] = AlphaClass_Full | AlphaClass_Partial;
            continue;
        }

        u32 format = (polygon->TexParam >> 26) & 0x7;
        u32 blendmode = (attr >> 4) & 0x3;
        u8 value;
        if (!texturing || format == 0 || (blendmode & 1))
            value = AlphaClass_Full;
        else
            value = TextureAlphaClass(vram, polygon->TexParam);
        TransAlphaClass[i] = value;

#ifdef MELONADE_DEBUG_TOOLS
        if (TransStats)
        {
            GLTransStats::Counters& sec = TransStats->Sec;
            sec.NeedOpaque++;
            if (value == AlphaClass_Full)          sec.Full++;
            else if (value == AlphaClass_Partial)  sec.Partial++;
            else if (value != 0)                   sec.Mixed++;
            else                                   sec.Neither++;
        }
#endif
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (TransStats)
    {
        s64 ns = GLStatsNowNs() - start;
        TransStats->Sec.ScanNs += ns;
        TransStats->Sec.PeakScanNs = std::max(TransStats->Sec.PeakScanNs, ns);
    }
#endif
}

// GLNoDiscard bit 1: whether the opaque shader can return a texel under alpha 31; scans every texel.
u8 GLRenderer::ScanOpaqueTexture(const u8* vram, u32 texparam, OpaqueTexEntry& entry)
{
    u32 format = (texparam >> 26) & 0x7;
    u32 addr = (texparam & 0xFFFF) << 3;
    u32 texels = (8u << ((texparam >> 20) & 0x7)) * (8u << ((texparam >> 23) & 0x7));
    const u32 vramSize = sizeof(GPU::VRAMFlat_Texture);

    entry.First0 = entry.First1 = 1;
    entry.Last0 = entry.Last1 = 0;

    u32 bytes = 0;
    switch (format)
    {
    case 2: bytes = texels / 4; break; // I2
    case 3: bytes = texels / 2; break; // I4
    case 4: bytes = texels; break;     // I8
    case 5: bytes = texels / 4; break; // 4x4 compressed: 4 bytes a block, plus the slot 1 index data
    case 7: bytes = texels * 2; break; // direct
    default: return TexScan_OutOfRange;
    }

    // Textures past TexMem's 512 KB read out of range, and a 4x4 texture across two slots takes palette words from two places.
    if (addr + bytes > vramSize)
        return TexScan_OutOfRange;
    if (format == 5 && (addr >> 17) != ((addr + bytes - 1) >> 17))
        return TexScan_OutOfRange;

    entry.First0 = addr / VRAMDirtyGranularity;
    entry.Last0 = (addr + bytes - 1) / VRAMDirtyGranularity;

#ifdef MELONADE_DEBUG_TOOLS
    if (OpaqueStats)
    {
        OpaqueStats->Sec.Textures++;
        OpaqueStats->Sec.Bytes += bytes;
    }
#endif

    const u8* p = vram + addr;
    bool found = false;
    if (format == 2)
    {
        // TextureFetch_I2: index 0 is alpha0, which TexParam bit 29 makes 0
        for (u32 i = 0; i < bytes && !found; i++)
        {
            u8 b = p[i];
            found = !(b & 0x03) || !(b & 0x0C) || !(b & 0x30) || !(b & 0xC0);
        }
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 3)
    {
        for (u32 i = 0; i < bytes && !found; i++)
            found = !(p[i] & 0x0F) || !(p[i] & 0xF0);
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 4)
    {
        for (u32 i = 0; i < bytes && !found; i++)
            found = p[i] == 0;
        return found ? TexScan_Index0 : TexScan_Opaque;
    }
    else if (format == 7)
    {
        // TextureFetch_Direct: alpha is bit 15, the high byte's bit 7 (addr is even)
        for (u32 i = 1; i < bytes && !found; i += 2)
            found = !(p[i] & 0x80);
        return found ? TexScan_Direct0 : TexScan_Opaque;
    }

    auto slot1Of = [](u32 a)
    {
        u32 s = 0x20000 + ((a & 0x1FFFC) >> 1);
        if (a >= 0x40000) s += 0x10000;
        return s;
    };
    entry.First1 = slot1Of(addr) / VRAMDirtyGranularity;
    entry.Last1 = (slot1Of(addr + bytes - 4) + 1) / VRAMDirtyGranularity;

    for (u32 i = 0; i < bytes && !found; i += 4)
    {
        u32 slot1 = slot1Of(addr + i);
        u32 palinfo = vram[slot1] | (vram[slot1 + 1] << 8);
        if ((palinfo >> 14) >= 2) continue;
        for (u32 j = 0; j < 4 && !found; j++)
        {
            u8 b = p[i + j];
            found = (b & 0x03) == 0x03 || (b & 0x0C) == 0x0C || (b & 0x30) == 0x30 || (b & 0xC0) == 0xC0;
        }
    }
    return found ? TexScan_Comp0 : TexScan_Opaque;
}

// GLNoDiscard bit 1: the cached ScanOpaqueTexture class, used while nothing it read has changed.
u8 GLRenderer::OpaqueTexClass(const u8* vram, u32 texparam)
{
    u32 key = texparam & 0x1FF0FFFF;
    u32 hash = (key * 2654435761u) >> 20; // OpaqueTexSlots = 4096
    u32 slot = hash;
    for (; OpaqueTexIndex[slot] >= 0; slot = (slot + 1) & (OpaqueTexSlots - 1))
    {
        const OpaqueTexEntry& e = OpaqueTex[OpaqueTexIndex[slot]];
        if (e.Key == key)
            return e.Value;
    }

    if (NumOpaqueTex == OpaqueTexMax)
    {
        // full: start over (textures that are still drawn get scanned again)
        ClearOpaqueTex();
        slot = hash;
    }

    OpaqueTexEntry& e = OpaqueTex[NumOpaqueTex];
    e.Key = key;
    e.Value = ScanOpaqueTexture(vram, texparam, e);
    OpaqueTexIndex[slot] = (s16)NumOpaqueTex;
    NumOpaqueTex++;
    return e.Value;
}

void GLRenderer::ClearOpaqueTex()
{
    memset(OpaqueTexIndex, 0xFF, sizeof(OpaqueTexIndex));
    NumOpaqueTex = 0;
}

// GLNoDiscard bit 1: drop cached scans that read a chunk changed by this frame's texture upload.
static_assert(VRAMDirtyGranularity == 512, "TexDirtyPrefix counts 512 byte chunks");
void GLRenderer::InvalidateOpaqueTex(const TexDirtyPrefix& dirty)
{
    if (dirty.Count() == 0)
        return;

    int kept = 0;
    for (int i = 0; i < NumOpaqueTex; i++)
    {
        const OpaqueTexEntry& e = OpaqueTex[i];
        if (dirty.Changed(e.First0, e.Last0) || dirty.Changed(e.First1, e.Last1))
            continue;
        OpaqueTex[kept++] = e;
    }
    if (kept == NumOpaqueTex)
        return;

    memset(OpaqueTexIndex, 0xFF, sizeof(OpaqueTexIndex));
    NumOpaqueTex = kept;
    for (int i = 0; i < kept; i++)
    {
        u32 slot = (OpaqueTex[i].Key * 2654435761u) >> 20;
        while (OpaqueTexIndex[slot] >= 0)
            slot = (slot + 1) & (OpaqueTexSlots - 1);
        OpaqueTexIndex[slot] = (s16)i;
    }
}

// GLNoDiscard bit 1: texture-decided opaque polygons get the no-discard key bit when the scan finds no texel under 31.
void GLRenderer::MarkScannedNoDiscard(const GPU& gpu, bool texturing)
{
#ifdef MELONADE_DEBUG_TOOLS
    s64 start = OpaqueStats ? GLStatsNowNs() : 0;
#endif
    const u8* vram = gpu.VRAMFlat_Texture;
    for (int i = 0; i < NumFinalPolys; i++)
    {
        RendererPolygon& rp = PolygonList[i];
        if (NoDiscardClass(rp.PolyData, texturing) != NoDiscard_Scan)
            continue;
        if (OpaqueTexClass(vram, rp.PolyData->TexParam) == TexScan_Opaque)
            rp.RenderKey |= RenderKey_NoDiscard;
    }
#ifdef MELONADE_DEBUG_TOOLS
    if (OpaqueStats)
        OpaqueStats->Sec.NdScanNs += GLStatsNowNs() - start;
#endif
}

namespace
{
// Heap decodes go into TexHeap on unit 2; restore the active unit so later binds do not land there.
struct TexHeapUploader : GLTexHeap::UploadSink
{
    bool Active = false;
    GLint PrevUnit = GL_TEXTURE0;
    GLenum Unit = 0;
    void Select(GLenum unit)
    {
        if (!Active)
        {
            glGetIntegerv(GL_ACTIVE_TEXTURE, &PrevUnit);
            Active = true;
        }
        if (Unit != unit)
        {
            glActiveTexture(unit);
            Unit = unit;
        }
    }
    void Upload(u32 x, u32 y, u32 w, u32 h, const u8* data) override
    {
        Select(GL_TEXTURE2);
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, data);
    }
    // GLTexCache 128: the color plane, bound on unit 4, uploaded like TexPalLinear.
    void UploadColor(u32 x, u32 y, u32 w, u32 h, const u16* data) override
    {
        Select(GL_TEXTURE4);
        glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, data);
    }
    void Restore()
    {
        if (Active)
            glActiveTexture((GLenum)PrevUnit);
        Active = false;
        Unit = 0;
    }
};
}

// GLTexCache: textured polygons the heap holds or can decode in the frame budget read it (TexWord = 0x40000000 | offset).
bool GLRenderer::AssignTexCache(const GPU& gpu, bool texturing)
{
    bool anyFull = false;
#ifdef MELONADE_DEBUG_TOOLS
    GLTexCacheStats* st = TexCacheStats.get();
    s64 start = st ? GLStatsNowNs() : 0;
    TexHeap->Timing = st != nullptr;
#endif
    TexHeap->BeginFrame();
    // GPU::GLTexCache 128: only with programs built for it and the plane there
    bool colorPlane = TexColorPlane && TexColorID != 0 && TexHeap->ColorPlane();

    if (texturing)
    {
        const u8* vram = gpu.VRAMFlat_Texture;
        TexHeapUploader uploader;
        // Polygons in a row often share a texture, so the last answer is reused for the same TexParam and palette.
        u32 lastParam = 0, lastPal = 0, lastOffset = 0;
        int lastResult = -1;
        GLTexHeap::Plane lastPlane = GLTexHeap::PlaneNone;
        for (int i = 0; i < NumFinalPolys; i++)
        {
            RendererPolygon& rp = PolygonList[i];
            const Polygon* polygon = rp.PolyData;
            u32 format = (polygon->TexParam >> 26) & 0x7;
            if (polygon->IsShadowMask || format == 0)
                continue;

            int result;
            u32 offset = 0;
            GLTexHeap::Plane plane = GLTexHeap::PlaneNone;
            if (lastResult >= 0 && polygon->TexParam == lastParam && polygon->TexPalette == lastPal)
            {
                offset = lastOffset;
                result = lastResult < GLTexHeap::NumServed ? GLTexHeap::Hit : lastResult;
                plane = lastPlane;
            }
            else
            {
                result = TexHeap->Use(vram, polygon->TexParam, polygon->TexPalette, uploader, offset, plane);
                lastParam = polygon->TexParam;
                lastPal = polygon->TexPalette;
                lastOffset = offset;
                lastResult = result;
                lastPlane = plane;
            }
            bool color = false, colorFull = false;
            if (result < GLTexHeap::NumServed)
            {
                rp.TexWord = 0x40000000 | offset;
                // Step 4a (128): the color plane's bits 22 (has one) and 23 (alpha from the record); 4b only while PlaneOk.
                if (colorPlane && plane == GLTexHeap::PlaneOk)
                {
                    color = true;
                    rp.TexWord |= TexWord_Color | ((format == 1 || format == 6) ? TexWord_RecAlpha : 0);
                }
                else if (TexColorOnly)
                {
                    // 256: cache-only programs have no record path, so a served texture without a color plane uses the twins.
                    colorFull = true;
                    rp.RenderKey |= RenderKey_TexFull;
                    anyFull = true;
                }
            }
            else if (TexCacheOnly)
            {
                // step 2: the old path is only in the twins. a key bit, so batches split here
                rp.RenderKey |= RenderKey_TexFull;
                anyFull = true;
            }

#ifdef MELONADE_DEBUG_TOOLS
            if (st)
            {
                // as CountOpaqueR1's: the shoelace area of the 1x vertices, in screens
                s64 sum = 0;
                u32 n = polygon->NumVertices;
                for (u32 j = 0; j < n; j++)
                {
                    const Vertex* va = polygon->Vertices[j];
                    const Vertex* vb = polygon->Vertices[(j + 1) < n ? (j + 1) : 0];
                    sum += (s64)va->FinalPosition[0] * vb->FinalPosition[1] - (s64)vb->FinalPosition[0] * va->FinalPosition[1];
                }
                double area = (sum < 0 ? -sum : sum) / (2.0 * 256 * 192);
                st->Sec.Polys[result]++;
                st->Sec.Area[result] += area;
                st->Sec.FormatArea[format] += area;
                if (result < GLTexHeap::NumServed)
                    st->Sec.FormatServed[format] += area;
                if (color)
                {
                    st->Sec.ColorPolys++;
                    st->Sec.ColorArea += area;
                }
                if (colorFull)
                {
                    st->Sec.ColorFullPolys++;
                    st->Sec.ColorFullArea += area;
                }
                // step 4b: served color-format polygons that read their records instead
                if (result < GLTexHeap::NumServed && plane == GLTexHeap::PlaneVolatile)
                {
                    st->Sec.ColorVolPolys++;
                    st->Sec.ColorVolArea += area;
                }
                if (result < GLTexHeap::NumServed && plane == GLTexHeap::PlaneBudget)
                {
                    st->Sec.ColorBudgetPolys++;
                    st->Sec.ColorBudgetArea += area;
                }
            }
#endif
        }
        uploader.Restore();
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (st)
    {
        s64 ns = GLStatsNowNs() - start;
        st->Sec.Frames++;
        st->Sec.Entries += TexHeap->NumEntries();
        st->Sec.UsedTexels += TexHeap->UsedTexels();
        if (TexHeap->ColorPlane())
            st->Sec.PalVolEntries += TexHeap->NumPalVolatile();
        st->Sec.AssignNs += ns;
        st->Sec.AssignPeakNs = std::max(st->Sec.AssignPeakNs, ns);

        // Step 2's batches: opaque and translucent polygons in list order, with and without RenderKey_TexFull.
        for (int translucent = 0; translucent < 2; translucent++)
        {
            bool cur = false;
            for (int i = 0; i < NumFinalPolys; )
            {
                const RendererPolygon* rp = &PolygonList[i];
                if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent != (translucent != 0)) { i++; continue; }
                bool full = PolyFull(rp);
                if (full != cur) { st->Sec.Switches++; cur = full; }
                st->Sec.Draws++;
                int end = i;
                while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType && PolygonList[end].RenderKey == rp->RenderKey)
                {
                    if (PolyFull(&PolygonList[end])) st->Sec.FullPolys++;
                    end++;
                }
                i = end;
            }
            if (cur) st->Sec.Switches++;

            for (int i = 0; i < NumFinalPolys; )
            {
                const RendererPolygon* rp = &PolygonList[i];
                if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent != (translucent != 0)) { i++; continue; }
                u32 key = rp->RenderKey & ~RenderKey_TexFull;
                st->Sec.DrawsBase++;
                int end = i + 1;
                while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                       && (PolygonList[end].RenderKey & ~RenderKey_TexFull) == key)
                    end++;
                i = end;
            }
        }
    }
#endif
    return anyFull;
}

#ifdef MELONADE_DEBUG_TOOLS
// SceneStats GLOPAQUE: the class of a modulate/toon/highlight texture at alpha 31, by the same scan as bit 1.
u8 GLRenderer::OpaqueTextureClass(const u8* vram, u32 texparam)
{
    u32 format = (texparam >> 26) & 0x7;
    bool color0 = (texparam & (1u << 29)) != 0;
    // alpha0 is 1.0: every texel comes out opaque without looking
    if (format >= 2 && format <= 4 && !color0)
        return GLOpaqueStats::TexPal;

    switch (OpaqueTexClass(vram, texparam))
    {
    case TexScan_Opaque: return GLOpaqueStats::TexOpaque;
    case TexScan_Index0: return GLOpaqueStats::Color0;
    case TexScan_Direct0: return GLOpaqueStats::Direct0;
    case TexScan_Comp0: return GLOpaqueStats::Comp0;
    default: return GLOpaqueStats::OutOfRange;
    }
}

// SceneStats GLOPAQUE: after ClassifyTransAlpha, by FinalColor and the opaque discard; counts only.
void GLRenderer::CountOpaqueR1(const GPU& gpu)
{
    GLOpaqueStats& st = *OpaqueStats;
    s64 start = GLStatsNowNs();

    bool wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;
    int b = wbuffer ? 1 : 0;
    st.Sec.Frames++;
    if (wbuffer) st.Sec.WFrames++;
    else         st.Sec.ZFrames++;

    bool texturing = (gpu.GPU3D.RenderDispCnt & (1<<0)) != 0;
    const u8* vram = gpu.VRAMFlat_Texture;

    for (int i = 0; i < NumFinalPolys; i++)
    {
        const Polygon* polygon = PolygonList[i].PolyData;
        if (polygon->IsShadowMask) continue;

        u32 attr = polygon->Attr;
        u32 alpha = (attr >> 16) & 0x1F;
        u32 format = (polygon->TexParam >> 26) & 0x7;
        u32 blendmode = (attr >> 4) & 0x3;

        int cls;
        if (polygon->Translucent)
        {
            if (alpha != 31) continue; // a plain translucent polygon, never in the opaque shader
            u8 v = TransAlphaClass[i];
            if (v == AlphaClass_Full)       cls = GLOpaqueStats::NeedFull;
            else if (v & AlphaClass_Full)   cls = GLOpaqueStats::NeedMixed;
            else                            cls = GLOpaqueStats::NeedNone;
        }
        else if (alpha == 0)
            cls = GLOpaqueStats::Alpha0;
        else if (!texturing || format == 0)
            cls = GLOpaqueStats::Untex;
        else if (blendmode & 1)
            cls = GLOpaqueStats::Decal;
        else
            cls = OpaqueTextureClass(vram, polygon->TexParam);

        s64 sum = 0;
        u32 n = polygon->NumVertices;
        for (u32 j = 0; j < n; j++)
        {
            const Vertex* va = polygon->Vertices[j];
            const Vertex* vb = polygon->Vertices[(j + 1) < n ? (j + 1) : 0];
            sum += (s64)va->FinalPosition[0] * vb->FinalPosition[1] - (s64)vb->FinalPosition[0] * va->FinalPosition[1];
        }
        double area = (sum < 0 ? -sum : sum) / (2.0 * 256 * 192);

        st.Sec.Polys[b][cls]++;
        st.Sec.Area[b][cls] += area;
        if (!wbuffer && (PolygonList[i].RenderKey & RenderKey_NoDiscard))
        {
            st.Sec.NoDiscard++;
            st.Sec.NoDiscardArea += area;
        }
    }

    // GLNoDiscard's batches: the opaque loop over the same list with and without the key bit.
    if (!wbuffer)
    {
        bool cur = false;
        for (int i = 0; i < NumFinalPolys; )
        {
            const RendererPolygon* rp = &PolygonList[i];
            if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent) { i++; continue; }

            bool nd = (rp->RenderKey & RenderKey_NoDiscard) != 0;
            if (nd != cur) { st.Sec.ProgSwitches++; cur = nd; }
            st.Sec.Draws++;
            int end = i + 1;
            // without GPU::GLTexCache step 2's bit, whose batches GLTEXCACHE counts
            while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                   && (PolygonList[end].RenderKey & ~RenderKey_TexFull) == (rp->RenderKey & ~RenderKey_TexFull))
                end++;
            i = end;
        }
        if (cur) st.Sec.ProgSwitches++;

        for (int i = 0; i < NumFinalPolys; )
        {
            const RendererPolygon* rp = &PolygonList[i];
            if (rp->PolyData->IsShadowMask || rp->PolyData->Translucent) { i++; continue; }

            u32 key = rp->RenderKey & ~(RenderKey_NoDiscard | RenderKey_TexFull);
            st.Sec.DrawsBase++;
            int end = i + 1;
            while (end < NumFinalPolys && PolygonList[end].PrimType == rp->PrimType
                   && (PolygonList[end].RenderKey & ~(RenderKey_NoDiscard | RenderKey_TexFull)) == key)
                end++;
            i = end;
        }
    }

    st.Sec.ScanNs += GLStatsNowNs() - start;
}
#endif

}
