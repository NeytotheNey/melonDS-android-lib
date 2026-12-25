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

#ifndef GPU3D_CLIP_H
#define GPU3D_CLIP_H

#include "types.h"

namespace melonDS
{

enum class ClipResult
{
    Inside,
    Outside, // no vertices would be left
    Crosses, // has to go through ClipToPlanes
};

// The most vertices a polygon can have, and the room ClipToPlanes needs for its copies and the new ones of six passes.
constexpr int MaxClipVertices = 10;
constexpr int ClipPoolSize = 4 + 6 * MaxClipVertices;

template<typename V>
ClipResult TestClip(const V* const* verts, int nverts, int clipstart)
{
    bool allInside = true;
    for (int i = clipstart; i < nverts; i++)
    {
        const s32* pos = verts[i]->Position;
        const s32 w = pos[3];
        if (w < 0 || pos[0] > w || pos[0] < -w || pos[1] > w || pos[1] < -w || pos[2] > w || pos[2] < -w)
        {
            allInside = false;
            break;
        }
    }
    if (allInside)
        return ClipResult::Inside;

    // the first two vertices of such a strip polygon stay whatever happens to the others
    if (clipstart != 0)
        return ClipResult::Crosses;

    // A new vertex is a + trunc(t * (b - a)) in w and each p, 0 < t <= 1, so p > w (or p < -w) for all vertices holds until that plane's pass drops them.
    constexpr u32 Range = 1 << 28; // below it nothing in ClipSegment overflows
    u32 reach = 0;
    bool above[3] = {true, true, true}, below[3] = {true, true, true};
    for (int i = 0; i < nverts; i++)
    {
        const s32* pos = verts[i]->Position;
        const s32 w = pos[3];
        const s32 negw = (s32)(0u - (u32)w);
        reach |= (u32)w + Range;
        for (int comp = 0; comp < 3; comp++)
        {
            const s32 p = pos[comp];
            reach |= (u32)p + Range;
            above[comp] &= p > w;
            below[comp] &= p < negw;
        }
    }
    if (reach >= Range * 2)
        return ClipResult::Crosses;
    return (above[0] | above[1] | above[2] | below[0] | below[1] | below[2]) ? ClipResult::Outside : ClipResult::Crosses;
}

template<int comp, s32 plane, bool attribs, typename V>
void ClipSegment(V* outbuf, const V* vin, const V* vout)
{
    s64 factor_num = vin->Position[3] - (plane*vin->Position[comp]);
    s32 factor_den = factor_num - (vout->Position[3] - (plane*vout->Position[comp]));

#define INTERPOLATE(var)  { outbuf->var = (vin->var + ((vout->var - vin->var) * factor_num) / factor_den); }

    if (comp != 0) INTERPOLATE(Position[0]);
    if (comp != 1) INTERPOLATE(Position[1]);
    if (comp != 2) INTERPOLATE(Position[2]);
    INTERPOLATE(Position[3]);
    outbuf->Position[comp] = plane*outbuf->Position[3];

    if constexpr (attribs)
    {
        INTERPOLATE(Color[0]);
        INTERPOLATE(Color[1]);
        INTERPOLATE(Color[2]);

        INTERPOLATE(TexCoords[0]);
        INTERPOLATE(TexCoords[1]);
    }

    outbuf->Clipped = true;

#undef INTERPOLATE
}

// Replaces each vertex outside one plane by new ones on its edges to neighbors inside; pool is where the next new one goes.
template<int comp, s32 plane, bool attribs, typename V>
int ClipAgainstHalf(V** out, V* const* in, V*& pool, int nverts, int clipstart)
{
    auto isOutside = [](const V* vtx)
    {
        const s32 p = vtx->Position[comp], w = vtx->Position[3];
        return plane > 0 ? p > w : p < (s32)(0u - (u32)w);
    };

    int c = clipstart;
    for (int i = 0; i < clipstart; i++)
        out[i] = in[i];
    // a twisted quad can get more vertices than there is room for
    auto clipSegment = [&](const V* vtx, const V* inside)
    {
        if (c == MaxClipVertices) [[unlikely]]
            return;
        ClipSegment<comp, plane, attribs>(pool, vtx, inside);
        out[c++] = pool++;
    };

    for (int i = clipstart; i < nverts; i++)
    {
        V* vtx = in[i];
        if (!isOutside(vtx))
        {
            if (c < MaxClipVertices)
                out[c++] = vtx;
            continue;
        }

        const V* vprev = in[i > 0 ? i-1 : nverts-1];
        if (!isOutside(vprev))
            clipSegment(vtx, vprev);

        const V* vnext = in[i+1 < nverts ? i+1 : 0];
        if (!isOutside(vnext))
            clipSegment(vtx, vnext);
    }
    return c;
}

template<int comp, bool attribs, typename V>
int ClipAgainstPlane(V** verts, V*& pool, int nverts, int clipstart, bool clipFar)
{
    if (nverts >= clipstart)
    {
        bool allInside = true;
        for (int i = clipstart; i < nverts; i++)
        {
            const s32 w = verts[i]->Position[3];
            const s32 p = verts[i]->Position[comp];
            if (comp == 2 && !clipFar && p > w)
                return 0;
            if (w < 0 || p > w || p < -w)
                allInside = false;
        }
        if (allInside)
            return nverts;
    }

    V* temp[MaxClipVertices];
    nverts = ClipAgainstHalf<comp, 1, attribs>(temp, verts, pool, nverts, clipstart);
    nverts = ClipAgainstHalf<comp, -1, attribs>(verts, temp, pool, nverts, clipstart);

    // checkme
    if constexpr (attribs)
    {
        for (int i = 0; i < nverts; i++)
        {
            for (s32& color : verts[i]->Color)
                color |= 0xFFF;
        }
    }

    return nverts;
}

// Clips a polygon that TestClip says Crosses. The pointers in verts then go to vertices in pool, which are copies or new.
template<bool attribs, typename V>
int ClipToPlanes(const V** verts, V (&pool)[ClipPoolSize], int nverts, int clipstart, bool clipFar)
{
    // clip.
    // for each vertex:
    // if it's outside, check if the previous and next vertices are inside
    // if so, place a new vertex at the edge of the view volume

    // TODO: check for 1-dot polygons
    // TODO: the hardware seems to use a different algorithm. it reacts differently to vertices with W=0
    // some vertices that should get Y=-0x1000 get Y=0x1000 for some reason on hardware. it doesn't make sense.
    // clipping seems to process the Y plane before the X plane.

    V* clipped[MaxClipVertices];
    V* next = pool;
    for (int i = 0; i < nverts; i++)
    {
        *next = *verts[i];
        clipped[i] = next++;
    }

    nverts = ClipAgainstPlane<2, attribs>(clipped, next, nverts, clipstart, clipFar);
    nverts = ClipAgainstPlane<1, attribs>(clipped, next, nverts, clipstart, clipFar);
    nverts = ClipAgainstPlane<0, attribs>(clipped, next, nverts, clipstart, clipFar);

    for (int i = 0; i < nverts; i++)
        verts[i] = clipped[i];
    return nverts;
}

template<bool attribs, typename V>
int ClipPolygon(const V** verts, V (&pool)[ClipPoolSize], int nverts, int clipstart, bool clipFar)
{
    switch (TestClip(verts, nverts, clipstart))
    {
    case ClipResult::Inside: return nverts;
    case ClipResult::Outside: return 0;
    default: return ClipToPlanes<attribs>(verts, pool, nverts, clipstart, clipFar);
    }
}

}

#endif
