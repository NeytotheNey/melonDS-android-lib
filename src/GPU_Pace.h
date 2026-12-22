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

#ifndef GPU_PACE_H
#define GPU_PACE_H

#include <algorithm>
#include <chrono>

#include "OpenGLSupport.h"
#include "types.h"

namespace melonDS
{

// The pacing fences of GPU::GLPace and GPU::ComputePace: one per unfinished frame, oldest first; each renderer keeps its own policy and log.
struct PaceFenceQueue
{
    static constexpr int MaxFences = 8;

    // Above 0, a fence still unsignaled this long after it was made holds nothing (OpenGL's fence is not flushed when it is made).
    s64 StaleNs = 0;
    // passed to the first wait of WaitUntilOneLeft only
    GLbitfield FirstWaitFlags = 0;

    GLsync Fences[MaxFences] {};
    s64 MadeNs[MaxFences] {};
    int Count = 0;

    static s64 NowNs() noexcept
    {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    void Drop() noexcept
    {
        for (int i = 0; i < Count; i++)
            glDeleteSync(Fences[i]);
        Count = 0;
    }

    // the oldest count fences are done with
    void Pop(int count) noexcept
    {
        if (count <= 0) return;
        for (int i = 0; i < count; i++)
            glDeleteSync(Fences[i]);
        Count -= count;
        std::copy(Fences + count, Fences + count + Count, Fences);
        std::copy(MadeNs + count, MadeNs + count + Count, MadeNs);
    }

    // a fence for the commands sent so far; the oldest is forgotten past the room
    void Push() noexcept
    {
        if (Count == MaxFences)
            Pop(1);
        Fences[Count] = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        MadeNs[Count++] = StaleNs > 0 ? NowNs() : 0;
    }

    // Drops the finished fences in order, a failed poll counting as done, and returns how many were stale at nowNs (read only with StaleNs).
    u32 PollDone(s64 nowNs) noexcept
    {
        u32 stale = 0;
        int done = 0;
        while (done < Count)
        {
            bool signaled = glClientWaitSync(Fences[done], 0, 0) != GL_TIMEOUT_EXPIRED;
            if (!signaled && (StaleNs <= 0 || nowNs - MadeNs[done] < StaleNs))
                break;
            stale += !signaled;
            done++;
        }
        Pop(done);
        return stale;
    }

    // Waits until at most one fence is unfinished; returns false at the deadline, and adds the stale fences it dropped to stale.
    bool WaitUntilOneLeft(s64 deadlineNs, u32& stale) noexcept
    {
        GLbitfield flags = FirstWaitFlags;
        while (Count > 1)
        {
            s64 now = NowNs();
            s64 waitUntil = deadlineNs;
            if (StaleNs > 0)
            {
                s64 staleAt = MadeNs[0] + StaleNs;
                if (now >= staleAt)
                {
                    Pop(1);
                    stale++;
                    continue;
                }
                waitUntil = std::min(deadlineNs, staleAt);
            }
            if (now >= deadlineNs)
                return false;

            GLenum result = glClientWaitSync(Fences[0], flags, (GLuint64)(waitUntil - now));
            flags = 0;
            if (result != GL_TIMEOUT_EXPIRED)
                Pop(1);
        }
        return true;
    }
};

}

#endif
