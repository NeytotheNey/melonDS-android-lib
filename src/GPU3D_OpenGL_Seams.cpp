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

// GLRenderer's floor seams (GLSeams skirts) and edge outlines (GLEdgeMark edge flags)

#include "GPU3D_OpenGL.h"

#include <cmath>

#include "GPU.h"
#include "GPU3D_OpenGL_Internal.h"

namespace melonDS
{

// GLSeams bit 1: polygons that get a skirt are solid opaque ones: not translucent, wireframe, shadow or depth-equal.
bool GLRenderer::GrowsSeams(const Polygon* poly)
{
    u32 alpha = (poly->Attr >> 16) & 0x1F;
    return !poly->Translucent && alpha != 0 && !poly->IsShadow && !poly->IsShadowMask && !poly->Degenerate
        && !(poly->Attr & (1<<14)) && poly->NumVertices >= 3;
}

// rounded to the nearest, halves away from 0, without a libm call (these are small)
static inline s32 RoundToInt(double v)
{
    return v >= 0 ? (s32)(v + 0.5) : -(s32)(0.5 - v);
}

void GLRenderer::BuildSkirt(RendererPolygon* rp, u32 rim, u32& vidx, u32& sidx)
{
    const Polygon* poly = rp->PolyData;
    const u32 n = poly->NumVertices;
    if (vidx + n > MaxGLVertices || sidx + 6 * n > MaxSkirtIndices)
        return;

    const double scale = 1 << PosFrac;
    const double invScale = 1.0 / scale;
    const double dist = ScaleFactor > 1 ? 1.0 : 0.5;

    double px[10], py[10];
    for (u32 j = 0; j < n; j++)
    {
        u32 pos = VertexBuffer[(rim + j) * 7];
        px[j] = (pos & 0xFFFF) * invScale;
        py[j] = (pos >> 16) * invScale;
    }

    double area = 0;
    for (u32 j = 0; j < n; j++)
    {
        u32 k = (j + 1 == n) ? 0 : j + 1;
        area += px[j] * py[k] - px[k] * py[j];
    }
    if (std::abs(area) < 1.0 / 64)
        return;
    const double sign = area > 0 ? 1.0 : -1.0;

    // the outward unit normal of edge j (vertex j to j+1), none for an edge without length
    double ex[10], ey[10];
    bool has[10];
    bool allHas = true;
    for (u32 j = 0; j < n; j++)
    {
        u32 k = (j + 1 == n) ? 0 : j + 1;
        double dx = px[k] - px[j], dy = py[k] - py[j];
        double len = std::sqrt(dx * dx + dy * dy);
        has[j] = len > 1.0 / 1024;
        allHas &= has[j];
        if (has[j])
        {
            double invLen = sign / len;
            ex[j] = dy * invLen;
            ey[j] = -dx * invLen;
        }
    }

    // what's extrapolated: 1/W, color, texcoords and depth over W, where GL interpolates perspective-correct (all but Z depth)
    const bool wbuf = poly->WBuffer;
    enum { Q, R, G, B, S, T, Z, NumAttr };
    double attr[10][NumAttr];

    if (poly->FinalW[0] <= 0)
        return;
    const Vertex* vtx0 = poly->Vertices[0];
    s32 minW = poly->FinalW[0], maxW = minW;
    s32 minR = vtx0->FinalColor[0] >> 1, maxR = minR;
    s32 minG = vtx0->FinalColor[1] >> 1, maxG = minG;
    s32 minB = vtx0->FinalColor[2] >> 1, maxB = minB;
    s32 minS = vtx0->TexCoords[0], maxS = minS;
    s32 minT = vtx0->TexCoords[1], maxT = minT;
    s32 minZ = poly->FinalZ[0], maxZ = minZ;
    {
        double q = 1.0 / minW;
        attr[0][Q] = q;
        attr[0][R] = minR * q;
        attr[0][G] = minG * q;
        attr[0][B] = minB * q;
        attr[0][S] = minS * q;
        attr[0][T] = minT * q;
        attr[0][Z] = wbuf ? minZ * q : (double)minZ;
    }
    for (u32 j = 1; j < n; j++)
    {
        const Vertex* vtx = poly->Vertices[j];
        const s32 fw = poly->FinalW[j];
        if (fw <= 0)
            return;
        const s32 r = vtx->FinalColor[0] >> 1;
        const s32 g = vtx->FinalColor[1] >> 1;
        const s32 b = vtx->FinalColor[2] >> 1;
        const s32 s = vtx->TexCoords[0];
        const s32 t = vtx->TexCoords[1];
        const s32 fz = poly->FinalZ[j];

        double q = 1.0 / fw;
        attr[j][Q] = q;
        attr[j][R] = r * q;
        attr[j][G] = g * q;
        attr[j][B] = b * q;
        attr[j][S] = s * q;
        attr[j][T] = t * q;
        attr[j][Z] = wbuf ? fz * q : (double)fz;

        minW = std::min(minW, fw); maxW = std::max(maxW, fw);
        minR = std::min(minR, r);  maxR = std::max(maxR, r);
        minG = std::min(minG, g);  maxG = std::max(maxG, g);
        minB = std::min(minB, b);  maxB = std::max(maxB, b);
        minS = std::min(minS, s);  maxS = std::max(maxS, s);
        minT = std::min(minT, t);  maxT = std::max(maxT, t);
        minZ = std::min(minZ, fz); maxZ = std::max(maxZ, fz);
    }
    double lo[NumAttr] = {(double)minW, (double)minR, (double)minG, (double)minB, (double)minS, (double)minT, (double)minZ};
    double hi[NumAttr] = {(double)maxW, (double)maxR, (double)maxG, (double)maxB, (double)maxS, (double)maxT, (double)maxZ};
    // W and depth may go past the polygon's range, by up to its own span
    for (int a : {(int)Q, (int)Z})
    {
        double span = hi[a] - lo[a];
        lo[a] -= span;
        hi[a] += span;
    }
    lo[Q] = std::max(lo[Q], 1.0);
    hi[Q] = std::min(hi[Q], 65535.0);
    lo[Z] = std::max(lo[Z], 0.0);
    hi[Z] = std::min(hi[Z], (double)0xFFFFFF);
    for (int a : {(int)S, (int)T})
    {
        if (hi[a] - lo[a] >= 2)
        {
            lo[a] += 1;
            hi[a] -= 1;
        }
        else
            lo[a] = hi[a] = std::floor((lo[a] + hi[a]) / 2);
    }

    const bool edgeMark = EdgeMark != 0;
    const bool edgeLines = EdgeMark == 1 && EdgeSet == EdgeLineShader;
    const bool edgeBox = edgeMark && (EdgeFast & 1);
    const u32 outer = vidx;
    for (u32 j = 0; j < n; j++)
    {
        // the outer corner starts as a copy of the rim vertex: the polygon's words, its edge info
        u32* v = &VertexBuffer[(outer + j) * 7];
        memcpy(v, &VertexBuffer[(rim + j) * 7], 7 * sizeof(u32));
        if (edgeMark)
            EdgeInfoBuffer[outer + j] = EdgeInfoBuffer[rim + j];
        if (edgeLines)
            memcpy(&EdgeLineBuffer[(outer + j) * 12], &EdgeLineBuffer[(rim + j) * 12], 12 * sizeof(float));

        // the edges into and out of this corner, past any without length
        int ea = -1, eb = -1;
        u32 p2;
        if (allHas)
        {
            ea = (j == 0) ? (int)(n - 1) : (int)(j - 1);
            eb = (int)j;
            p2 = (j + 1 == n) ? 0 : j + 1;
        }
        else
        {
            u32 i = (j == 0) ? n - 1 : j - 1;
            for (u32 t = 0; t < n; t++)
            {
                if (has[i]) { ea = (int)i; break; }
                i = (i == 0) ? n - 1 : i - 1;
            }
            i = j;
            for (u32 t = 0; t < n; t++)
            {
                if (has[i]) { eb = (int)i; break; }
                i = (i + 1 == n) ? 0 : i + 1;
            }
            if (ea < 0 || eb < 0 || ea == eb)
                continue;
            p2 = ((u32)eb + 1 == n) ? 0 : (u32)eb + 1;
        }

        double mx = ex[ea] + ex[eb], my = ey[ea] + ey[eb];
        double denom = 1.0 + ex[ea] * ex[eb] + ey[ea] * ey[eb];
        double ox, oy;
        if (denom >= 0.5)
        {
            // where the two moved edges meet, at most twice the distance out
            double s = dist / denom;
            ox = mx * s;
            oy = my * s;
        }
        else
        {
            double ml = std::sqrt(mx * mx + my * my);
            if (ml < 1.0 / 1024)
                continue;
            double s = (2.0 * dist) / ml;
            ox = mx * s;
            oy = my * s;
        }

        u32 nx = (u32)std::clamp(RoundToInt((px[j] + ox) * scale), 0, 0xFFFF);
        u32 ny = (u32)std::clamp(RoundToInt((py[j] + oy) * scale), 0, 0xFFFF);
        ox = nx * invScale - px[j];
        oy = ny * invScale - py[j];
        v[0] = nx | (ny << 16);
        // GPU::GLEdgeFast bit 0's box takes the skirt in too
        if (edgeBox)
        {
            s32 x = nx >> PosFrac, y = ny >> PosFrac;
            OpaqueBox[0] = std::min(OpaqueBox[0], x - 1);
            OpaqueBox[1] = std::min(OpaqueBox[1], y - 1);
            OpaqueBox[2] = std::max(OpaqueBox[2], x + 2);
            OpaqueBox[3] = std::max(OpaqueBox[3], y + 2);
        }

        // the plane of this corner's triangle with the vertices the two edges lead to
        u32 p1 = (u32)ea;
        double x1 = px[p1] - px[j], y1 = py[p1] - py[j];
        double x2 = px[p2] - px[j], y2 = py[p2] - py[j];
        double det = x1 * y2 - x2 * y1;
        if (std::abs(det) < 0.25)
            continue;

        // f(corner + o) = f0 + grad . o, the gradient from the two edges: (f1 - f0) c1 + (f2 - f0) c2
        double invDet = 1.0 / det;
        double c1 = (y2 * ox - x2 * oy) * invDet, c2 = (x1 * oy - y1 * ox) * invDet;
        double out[NumAttr];
        for (int a = 0; a < NumAttr; a++)
        {
            double f0 = attr[j][a];
            out[a] = f0 + (attr[p1][a] - f0) * c1 + (attr[p2][a] - f0) * c2;
        }
        if (out[Q] <= 0)
            continue;
        double w = 1.0 / out[Q];
        for (int a = R; a <= T; a++)
            out[a] *= w;
        if (wbuf)
            out[Z] *= w;
        w = std::clamp(w, lo[Q], hi[Q]);
        for (int a = R; a < NumAttr; a++)
            out[a] = std::clamp(out[a], lo[a], hi[a]);

        u32 z, zattr;
        PackDepth((u32)RoundToInt(out[Z]), poly->PreciseDepth, z, zattr);
        v[1] = z | ((u32)RoundToInt(w) << 16);
        v[2] = (v[2] & 0xFF000000) | (u32)RoundToInt(out[R]) | ((u32)RoundToInt(out[G]) << 8) | ((u32)RoundToInt(out[B]) << 16);
        v[3] = (u16)(s16)RoundToInt(out[S]) | ((u32)(u16)(s16)RoundToInt(out[T]) << 16);
        v[4] = (v[4] & ~((0xFFu << 16) | 0xFu)) | zattr;
    }
    vidx += n;

    // two triangles an edge, rim j and j+1 to their outer corners
    for (u32 j = 0; j < n; j++)
    {
        if (!has[j])
            continue;
        u32 k = (j + 1 == n) ? 0 : j + 1;
        SkirtIndexBuffer[sidx++] = rim + j;
        SkirtIndexBuffer[sidx++] = rim + k;
        SkirtIndexBuffer[sidx++] = outer + k;
        SkirtIndexBuffer[sidx++] = rim + j;
        SkirtIndexBuffer[sidx++] = outer + k;
        SkirtIndexBuffer[sidx++] = outer + j;
        rp->NumSkirtIndices += 6;
    }
}

// Edge flags: a fragment is flagged when a neighbor one DS pixel away is outside an edge half plane, like software.
void GLRenderer::BuildEdges(const RendererPolygon* rp, u32 vidxFirst, u32 vidxEnd)
{
    const Polygon* poly = rp->PolyData;
    u32 info = 0;

    bool opaqueDraw = !poly->IsShadowMask
        && (!poly->Translucent || (poly->Attr & 0x001F0000) == 0x001F0000);
    // GLEdgeFast bit 0: where the edge pass can find flags, around the vertices of opaque draws.
    if (opaqueDraw && (EdgeFast & 1))
    {
        // (vertex positions are in 1/(1 << PosFrac) target pixels, GPU::GLSeams)
        s32 round = (1 << PosFrac) - 1;
        for (u32 v = vidxFirst; v < vidxEnd; v++)
        {
            u32 pos = VertexBuffer[v * 7];
            s32 x = pos & 0xFFFF, y = pos >> 16;
            OpaqueBox[0] = std::min(OpaqueBox[0], (x >> PosFrac) - 1);
            OpaqueBox[1] = std::min(OpaqueBox[1], (y >> PosFrac) - 1);
            OpaqueBox[2] = std::max(OpaqueBox[2], ((x + round) >> PosFrac) + 1);
            OpaqueBox[3] = std::max(OpaqueBox[3], ((y + round) >> PosFrac) + 1);
        }
    }
    // GPU::GLEdgeMark 2: every opaque fragment is flagged
    if (EdgeMark == 1 && opaqueDraw && poly->Type != 1 && NumEdges + poly->NumVertices <= MaxEdges)
    {
        u32 n = poly->NumVertices;
        // BetterPolygons' centre vertex comes first, before the rim
        u32 rim = vidxEnd - n;
        // in target pixels: the positions are in 1/(1 << PosFrac) of them (GPU::GLSeams)
        double unit = 1.0 / (1 << PosFrac);
        double x[10], y[10];
        for (u32 j = 0; j < n; j++)
        {
            u32 pos = VertexBuffer[(rim + j) * 7];
            x[j] = (pos & 0xFFFF) * unit;
            y[j] = (pos >> 16) * unit;
        }

        double area = 0;
        for (u32 j = 0; j < n; j++)
        {
            u32 k = (j + 1 == n) ? 0 : j + 1;
            area += x[j] * y[k] - x[k] * y[j];
        }

        if (area != 0)
        {
            double sign = area > 0 ? 1.0 : -1.0;
            u32 first = NumEdges;
            // GLEdgeFast bit 1: polygons with up to 4 edges carry them per vertex (EdgeLineBuffer), not in EdgeTex.
            bool lines = EdgeSet == EdgeLineShader;
            float line[12] {};
            u32 numLines = 0;
            for (u32 j = 0; j < n; j++)
            {
                u32 k = (j + 1 == n) ? 0 : j + 1;
                double dx = x[k] - x[j], dy = y[k] - y[j];
                double len = std::sqrt(dx * dx + dy * dy);
                if (len == 0.0) continue;

                // the inward normal: left of each edge when the area is positive
                double nx = -dy * sign / len, ny = dx * sign / len;
                double reach = ScaleFactor * std::max(std::abs(nx), std::abs(ny)) + 1.0 / 64;
                float e0 = (float)nx, e1 = (float)ny, e2 = (float)(-(nx * x[j] + ny * y[j]) - reach);
                if (lines && numLines < 4)
                {
                    line[numLines * 3 + 0] = e0;
                    line[numLines * 3 + 1] = e1;
                    line[numLines * 3 + 2] = e2;
                }
                numLines++;
                float* e = &EdgeData[NumEdges * 4];
                e[0] = e0;
                e[1] = e1;
                e[2] = e2;
                e[3] = 0.0f;
                NumEdges++;
            }
            if (lines && numLines > 0 && numLines <= 4)
            {
                // not in EdgeTex after all
                NumEdges = first;
                info = numLines << 16;
                for (u32 v = vidxFirst; v < vidxEnd; v++)
                    memcpy(&EdgeLineBuffer[v * 12], line, sizeof(line));
            }
            else if (NumEdges > first)
                info = first | ((NumEdges - first) << 16);
        }
    }

    for (u32 v = vidxFirst; v < vidxEnd; v++)
        EdgeInfoBuffer[v] = info;
}

// GLSeams bit 1: skirts of polygons RenderPolygonBatch draws together, in the same index order.
int GLRenderer::RenderSkirtBatch(int i) const
{
    const RendererPolygon* rp = &PolygonList[i];
    GLuint primtype = rp->PrimType;
    u32 key = rp->RenderKey;
    int numpolys = 0;
    u32 numindices = 0;

    for (int iend = i; iend < NumFinalPolys; iend++)
    {
        const RendererPolygon* cur_rp = &PolygonList[iend];
        if (cur_rp->PrimType != primtype) break;
        if (cur_rp->RenderKey != key) break;

        numpolys++;
        numindices += cur_rp->NumSkirtIndices;
    }

    if (numindices)
        glDrawElements(GL_TRIANGLES, numindices, GL_UNSIGNED_SHORT, (void*)(uintptr_t)(rp->SkirtIndicesOffset * 2));
    return numpolys;
}

}
