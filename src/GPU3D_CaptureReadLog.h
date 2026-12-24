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

#ifndef GPU3D_CAPTUREREADLOG_H
#define GPU3D_CAPTUREREADLOG_H

#ifdef MELONADE_DEBUG_TOOLS

#include <algorithm>
#include <chrono>

#include "Platform.h"
#include "types.h"

namespace melonDS
{

// Debug only (GPU::CaptureReadTiming): the CAPREAD line, which splits the time of CaptureReadback::Read.
class CaptureReadLog
{
public:
    enum Part { Poll, Map, Copy, Unmap, NumParts };

    // At each RenderFrame, so that a second without a copy has its line too.
    void Frame(bool on, const char* renderer, bool hardwareBuffer) noexcept
    {
        On = on;
        if (!on)
            return;
        s64 now = NowNs();
        if (StartNs == 0)
            StartNs = now;
        if (now - StartNs < 1000000000)
            return;

        auto avg = [this](Part part) { return Sum[part] / 1e3 / std::max(Copies, 1u); };
        auto max = [this](Part part) { return Max[part] / 1e3; };
        Platform::Log(Platform::LogLevel::Info, "CAPREAD %s buf=%d copies=%u poll=%.0f/%.0f map=%.0f/%.0f copy=%.0f/%.0f unmap=%.0f/%.0f\n",
            renderer, hardwareBuffer ? 1 : 0, Copies, avg(Poll), max(Poll), avg(Map), max(Map), avg(Copy), max(Copy), avg(Unmap), max(Unmap));
        *this = {};
        On = true;
        StartNs = now;
    }

    void Begin() noexcept
    {
        if (!On)
            return;
        Copies++;
        LastNs = NowNs();
    }

    // The time since Begin or the last Lap goes to this part.
    void Lap(Part part) noexcept
    {
        if (!On)
            return;
        s64 now = NowNs();
        Sum[part] += now - LastNs;
        Max[part] = std::max(Max[part], now - LastNs);
        LastNs = now;
    }

private:
    static s64 NowNs() noexcept
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool On = false;
    u32 Copies = 0;
    s64 StartNs = 0, LastNs = 0;
    s64 Sum[NumParts] {}, Max[NumParts] {};
};

}

#define CAPREAD_BEGIN() Log.Begin()
#define CAPREAD_LAP(part) Log.Lap(CaptureReadLog::part)
#else
#define CAPREAD_BEGIN() ((void)0)
#define CAPREAD_LAP(part) ((void)0)
#endif

#endif
