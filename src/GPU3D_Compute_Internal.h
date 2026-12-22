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

#ifndef GPU3D_COMPUTE_INTERNAL_H
#define GPU3D_COMPUTE_INTERNAL_H

// Helpers that GPU3D_Compute.cpp and its GPU3D_Compute_*.cpp parts share; only they include this.

#include <chrono>

#include "types.h"

namespace melonDS
{

static inline s64 SteadyNowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}

// debug builds: adds the time since the last lap to one of RenderFrame's COMPSLOW phases
#ifdef MELONADE_DEBUG_TOOLS
#define SLOW_LAP(phase) SlowLap(Slow.phase)
#else
#define SLOW_LAP(phase) ((void)0)
#endif

#endif
