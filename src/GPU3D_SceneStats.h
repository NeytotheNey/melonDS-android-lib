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

#ifndef GPU3D_SCENESTATS_H
#define GPU3D_SCENESTATS_H

#include "types.h"

namespace melonDS
{

struct SceneStatsCounters
{
    s64 LogStartNs = 0;
    u32 Frames = 0, Identical = 0, NoPolys = 0;
    u32 BG3D = 0, Tex = 0, Highlight = 0, AlphaTest = 0, Blend = 0, AA = 0, Edge = 0, Fog = 0, FogAlpha = 0, Bitmap = 0;
    u32 WBuffer = 0;
    u64 Polys = 0, Opaque = 0, Trans = 0, Shadow = 0, Mask = 0, Textured = 0, Untextured = 0, Lines = 0;
    double OverdrawOpaque = 0, OverdrawTrans = 0, OverdrawMask = 0;
    u32 PeakPolys = 0;
    double PeakOverdraw = 0;
    int Width = 256;
};

}

#endif
