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

// The outlines edge marking tests against and the skirts that close floor seams

#include "GPU3D_Vulkan_Scene.h"

#include <algorithm>
#include <cmath>

namespace melonDS
{

namespace
{

// The length of Polygon::Vertices.
constexpr u32 kMaxCorners = 10;

// What a skirt's corners carry on from the polygon: 1/W, color, texcoords and depth, over W where GL divides by it.
enum SkirtValue
{
    Value_Q,
    Value_R,
    Value_G,
    Value_B,
    Value_S,
    Value_T,
    Value_Depth,
    Value_Count,
};

struct Rim
{
    u32 Num;
    double X[kMaxCorners], Y[kMaxCorners];  // target pixels
    double Area;                            // twice the area, positive or negative by the winding
};

struct Skirt
{
    Rim Corners;
    // the outward unit normal of edge j (corner j to j + 1), none for an edge without length
    double NormalX[kMaxCorners], NormalY[kMaxCorners];
    bool HasLength[kMaxCorners];
    bool AllHaveLength;
    double Values[kMaxCorners][Value_Count];
    double Low[Value_Count], High[Value_Count];  // Value_Q's are W's
};

inline u32 Next(u32 j, u32 n) { return j + 1 == n ? 0 : j + 1; }
inline u32 Previous(u32 j, u32 n) { return j == 0 ? n - 1 : j - 1; }

// Rounded to the nearest, halves away from 0, without a libm call (these are small).
inline s32 RoundToInt(double v)
{
    return v >= 0 ? (s32)(v + 0.5) : -(s32)(0.5 - v);
}

void ReadRim(const VkScene& scene, u32 firstVertex, u32 n, Rim& rim)
{
    const double unit = 1.0 / (1 << scene.PosFrac);
    rim.Num = n;
    for (u32 j = 0; j < n; j++)
    {
        rim.X[j] = scene.Vertices[firstVertex + j].Position[0] * unit;
        rim.Y[j] = scene.Vertices[firstVertex + j].Position[1] * unit;
    }
    rim.Area = 0;
    for (u32 j = 0; j < n; j++)
    {
        const u32 k = Next(j, n);
        rim.Area += rim.X[j] * rim.Y[k] - rim.X[k] * rim.Y[j];
    }
}

// Returns the polygon's EdgeInfo, 0 for one without an area.
u32 AddOutline(VkScene& scene, u32 firstVertex, u32 n)
{
    Rim rim;
    ReadRim(scene, firstVertex, n, rim);
    if (rim.Area == 0)
        return 0;

    const double sign = rim.Area > 0 ? 1.0 : -1.0;
    const u32 first = scene.NumEdges;
    for (u32 j = 0; j < n; j++)
    {
        const u32 k = Next(j, n);
        const double dx = rim.X[k] - rim.X[j], dy = rim.Y[k] - rim.Y[j];
        const double len = std::sqrt(dx * dx + dy * dy);
        if (len == 0.0) continue;

        // the inward normal: left of each edge when the area is positive
        const double nx = -dy * sign / len, ny = dx * sign / len;
        const double reach = scene.Scale * std::max(std::abs(nx), std::abs(ny)) + 1.0 / 64;
        scene.Edges[scene.NumEdges++] = {(float)nx, (float)ny, (float)(-(nx * rim.X[j] + ny * rim.Y[j]) - reach), 0.0f};
    }
    const u32 num = scene.NumEdges - first;
    return num ? first | (num << 16) : 0;
}

// Skirts are for solid opaque polygons: not lines, translucent, wireframe, shadow or depth-equal.
bool GrowsSeams(const Polygon* poly)
{
    const u32 alpha = (poly->Attr >> 16) & 0x1F;
    return poly->Type != 1 && !poly->Translucent && alpha != 0 && !poly->IsShadow && !poly->IsShadowMask && !poly->Degenerate
        && !(poly->Attr & (1<<14)) && poly->NumVertices >= 3 && poly->NumVertices <= kMaxCorners;
}

void FindNormals(Skirt& skirt)
{
    const Rim& rim = skirt.Corners;
    const double sign = rim.Area > 0 ? 1.0 : -1.0;
    skirt.AllHaveLength = true;
    for (u32 j = 0; j < rim.Num; j++)
    {
        const u32 k = Next(j, rim.Num);
        const double dx = rim.X[k] - rim.X[j], dy = rim.Y[k] - rim.Y[j];
        const double len = std::sqrt(dx * dx + dy * dy);
        skirt.HasLength[j] = len > 1.0 / 1024;
        skirt.AllHaveLength &= skirt.HasLength[j];
        if (skirt.HasLength[j])
        {
            const double invLen = sign / len;
            skirt.NormalX[j] = dy * invLen;
            skirt.NormalY[j] = -dx * invLen;
        }
    }
}

// False for a polygon with a W that can't be divided by.
bool ReadValues(const Polygon* poly, Skirt& skirt)
{
    s32 low[Value_Count], high[Value_Count];
    for (u32 j = 0; j < poly->NumVertices; j++)
    {
        const Vertex* vtx = poly->Vertices[j];
        const s32 values[Value_Count] = {poly->FinalW[j], vtx->FinalColor[0] >> 1, vtx->FinalColor[1] >> 1, vtx->FinalColor[2] >> 1,
            vtx->TexCoords[0], vtx->TexCoords[1], poly->FinalZ[j]};
        if (values[Value_Q] <= 0)
            return false;

        double* out = skirt.Values[j];
        const double q = 1.0 / values[Value_Q];
        out[Value_Q] = q;
        for (int a = Value_R; a <= Value_T; a++)
            out[a] = values[a] * q;
        out[Value_Depth] = poly->WBuffer ? values[Value_Depth] * q : (double)values[Value_Depth];

        for (int a = 0; a < Value_Count; a++)
        {
            low[a] = j ? std::min(low[a], values[a]) : values[a];
            high[a] = j ? std::max(high[a], values[a]) : values[a];
        }
    }
    std::copy(std::begin(low), std::end(low), skirt.Low);
    std::copy(std::begin(high), std::end(high), skirt.High);
    return true;
}

// How far a corner's values may go: W and depth past the polygon's range by its own span, texcoords a step less than it.
void SetLimits(Skirt& skirt)
{
    double* low = skirt.Low;
    double* high = skirt.High;
    for (int a : {(int)Value_Q, (int)Value_Depth})
    {
        const double span = high[a] - low[a];
        low[a] -= span;
        high[a] += span;
    }
    low[Value_Q] = std::max(low[Value_Q], 1.0);
    high[Value_Q] = std::min(high[Value_Q], 65535.0);
    low[Value_Depth] = std::max(low[Value_Depth], 0.0);
    high[Value_Depth] = std::min(high[Value_Depth], (double)0xFFFFFF);
    for (int a : {(int)Value_S, (int)Value_T})
    {
        if (high[a] - low[a] >= 2)
        {
            low[a] += 1;
            high[a] -= 1;
        }
        else
            low[a] = high[a] = std::floor((low[a] + high[a]) / 2);
    }
}

// The edges into and out of corner j, past any without length; false when there aren't two.
bool FindCornerEdges(const Skirt& skirt, u32 j, u32& in, u32& out)
{
    const u32 n = skirt.Corners.Num;
    in = Previous(j, n);
    out = j;
    if (skirt.AllHaveLength)
        return true;
    for (u32 t = 1; t < n && !skirt.HasLength[in]; t++)
        in = Previous(in, n);
    for (u32 t = 1; t < n && !skirt.HasLength[out]; t++)
        out = Next(out, n);
    return skirt.HasLength[in] && skirt.HasLength[out] && in != out;
}

// How far out the corner between two edges goes, dist from both; false for two that turn back on each other.
bool FindCornerOffset(const Skirt& skirt, u32 in, u32 out, double dist, double& ox, double& oy)
{
    const double* ex = skirt.NormalX;
    const double* ey = skirt.NormalY;
    const double mx = ex[in] + ex[out], my = ey[in] + ey[out];
    const double denom = 1.0 + ex[in] * ex[out] + ey[in] * ey[out];
    double s;
    if (denom >= 0.5)
    {
        // where the two moved edges meet, at most twice the distance out
        s = dist / denom;
    }
    else
    {
        const double ml = std::sqrt(mx * mx + my * my);
        if (ml < 1.0 / 1024)
            return false;
        s = (2.0 * dist) / ml;
    }
    ox = mx * s;
    oy = my * s;
    return true;
}

// Corner j's values ox, oy further out, on the plane through it and corners p1 and p2 (Value_Q becomes W); false when that is too thin.
bool ExtendValues(const Skirt& skirt, bool wbuffer, u32 j, u32 p1, u32 p2, double ox, double oy, double (&out)[Value_Count])
{
    const Rim& rim = skirt.Corners;
    const double x1 = rim.X[p1] - rim.X[j], y1 = rim.Y[p1] - rim.Y[j];
    const double x2 = rim.X[p2] - rim.X[j], y2 = rim.Y[p2] - rim.Y[j];
    const double det = x1 * y2 - x2 * y1;
    if (std::abs(det) < 0.25)
        return false;

    // f(corner + o) = f0 + grad . o, the gradient from the two edges: (f1 - f0) c1 + (f2 - f0) c2
    const double invDet = 1.0 / det;
    const double c1 = (y2 * ox - x2 * oy) * invDet, c2 = (x1 * oy - y1 * ox) * invDet;
    for (int a = 0; a < Value_Count; a++)
    {
        const double f0 = skirt.Values[j][a];
        out[a] = f0 + (skirt.Values[p1][a] - f0) * c1 + (skirt.Values[p2][a] - f0) * c2;
    }
    if (out[Value_Q] <= 0)
        return false;

    const double w = 1.0 / out[Value_Q];
    for (int a = Value_R; a <= Value_T; a++)
        out[a] *= w;
    if (wbuffer)
        out[Value_Depth] *= w;
    out[Value_Q] = w;
    for (int a = 0; a < Value_Count; a++)
        out[a] = std::clamp(out[a], skirt.Low[a], skirt.High[a]);
    return true;
}

void StoreValues(const double (&values)[Value_Count], bool preciseDepth, VkSceneVertex& vertex)
{
    u32 z, attr;
    VkPackDepth((u32)RoundToInt(values[Value_Depth]), preciseDepth, z, attr);
    vertex.Position[2] = (u16)z;
    vertex.Position[3] = (u16)RoundToInt(values[Value_Q]);
    for (int i = 0; i < 3; i++)
        vertex.Color[i] = (u8)RoundToInt(values[Value_R + i]);
    vertex.TexCoord[0] = (s16)RoundToInt(values[Value_S]);
    vertex.TexCoord[1] = (s16)RoundToInt(values[Value_T]);
    vertex.Attr = (vertex.Attr & ~((0xFFu << 16) | 0xFu)) | attr;
}

// Moves a skirt vertex, so far a copy of corner j, out by a target pixel (half of one at 1x) and gives it the values there.
void MoveOut(const VkScene& scene, const Polygon* poly, const Skirt& skirt, u32 j, VkSceneVertex& vertex)
{
    const double dist = scene.Scale > 1 ? 1.0 : 0.5;
    u32 in, out;
    double ox, oy;
    if (!FindCornerEdges(skirt, j, in, out) || !FindCornerOffset(skirt, in, out, dist, ox, oy))
        return;

    const double scale = 1 << scene.PosFrac;
    const double invScale = 1.0 / scale;
    const Rim& rim = skirt.Corners;
    vertex.Position[0] = (u16)std::clamp(RoundToInt((rim.X[j] + ox) * scale), 0, 0xFFFF);
    vertex.Position[1] = (u16)std::clamp(RoundToInt((rim.Y[j] + oy) * scale), 0, 0xFFFF);
    ox = vertex.Position[0] * invScale - rim.X[j];
    oy = vertex.Position[1] * invScale - rim.Y[j];

    double values[Value_Count];
    if (ExtendValues(skirt, poly->WBuffer, j, in, Next(out, rim.Num), ox, oy, values))
        StoreValues(values, poly->PreciseDepth, vertex);
}

}

void BuildVkEdges(VkScene& scene, const VkScenePolygon& polygon, u32 firstVertex)
{
    const Polygon* poly = polygon.PolyData;
    const u32 n = poly->NumVertices;
    const bool opaqueDraw = !poly->IsShadowMask && (!poly->Translucent || (poly->Attr & 0x001F0000) == 0x001F0000);
    u32 info = 0;
    if (opaqueDraw && poly->Type != 1 && n <= kMaxCorners && scene.NumEdges + n <= kVkMaxEdges)
        info = AddOutline(scene, firstVertex, n);
    for (u32 v = firstVertex; v < scene.NumVertices; v++)
        scene.EdgeInfo[v] = info;
}

void BuildVkSkirt(VkScene& scene, VkScenePolygon& polygon, u32 firstVertex)
{
    const Polygon* poly = polygon.PolyData;
    const u32 n = poly->NumVertices;
    polygon.NumSkirtIndices = 0;
    if (!GrowsSeams(poly) || scene.NumVertices + n > kVkMaxVertices || scene.NumSkirtIndices + 6 * n > kVkMaxSkirtIndices)
        return;

    Skirt skirt;
    ReadRim(scene, firstVertex, n, skirt.Corners);
    if (std::abs(skirt.Corners.Area) < 1.0 / 64 || !ReadValues(poly, skirt))
        return;
    FindNormals(skirt);
    SetLimits(skirt);

    const u32 outer = scene.NumVertices;
    for (u32 j = 0; j < n; j++)
    {
        scene.Vertices[outer + j] = scene.Vertices[firstVertex + j];
        if (scene.EdgeMark)
            scene.EdgeInfo[outer + j] = scene.EdgeInfo[firstVertex + j];
        MoveOut(scene, poly, skirt, j, scene.Vertices[outer + j]);
    }
    scene.NumVertices += n;

    // two triangles an edge, corners j and j + 1 to their outer ones
    for (u32 j = 0; j < n; j++)
    {
        if (!skirt.HasLength[j])
            continue;
        const u32 k = Next(j, n);
        for (u32 index : {firstVertex + j, firstVertex + k, outer + k, firstVertex + j, outer + k, outer + j})
            scene.SkirtIndices[scene.NumSkirtIndices++] = (u16)index;
        polygon.NumSkirtIndices += 6;
    }
}

}
