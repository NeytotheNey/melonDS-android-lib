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

#include "GLThread.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <utility>

namespace melonDS
{

#ifdef MELONADE_DEBUG_TOOLS
static s64 NowNs() noexcept
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
#endif

GLThread::GLThread(std::function<bool()> acquire, std::function<void()> release) noexcept
    : Acquire(std::move(acquire)), Release(std::move(release))
{
}

GLThread::~GLThread()
{
    Stop();
}

bool GLThread::Start() noexcept
{
    Thread = Platform::Thread_Create([this]() { ThreadFunc(); }, "GLThread");
    if (!Thread)
        return false;

    {
        std::unique_lock lock(Mutex);
        DoneWake.wait(lock, [&]() { return State != Starting; });
    }
    if (State == Failed)
    {
        Stop();
        return false;
    }
    return true;
}

void GLThread::Stop() noexcept
{
    if (!Thread)
        return;

    if (State == Running)
        Wait(Reason_Park);
    {
        std::lock_guard lock(Mutex);
        Stopping = true;
    }
    WorkWake.notify_one();
    Platform::Thread_Wait(Thread);
    Platform::Thread_Free(Thread);
    Thread = nullptr;
}

void GLThread::SetSync(bool sync) noexcept
{
    // the jobs before may still use what this frame shares with them
    if (sync)
        Wait(Reason_Sync);
    Sync = sync;
}

GLThread::Job& GLThread::NextJob(Kind kind, bool isFrameEnd) noexcept
{
    u64 ticket = LastTicket() + 1;
    if (ticket > RingSize)
        WaitFor(Reason_Buffers, ticket - RingSize);

    Job& job = Jobs[ticket % RingSize];
#ifdef MELONADE_DEBUG_TOOLS
    job.JobKind = kind;
    job.FrameEndNs = isFrameEnd ? NowNs() : 0;
#endif
    return job;
}

u64 GLThread::Publish(bool isFrameEnd) noexcept
{
    u64 ticket;
    {
        std::lock_guard lock(Mutex);
        ticket = Queued.load(std::memory_order_relaxed) + 1;
        Queued.store(ticket, std::memory_order_relaxed);
    }
    WorkWake.notify_one();
    if (Sync)
        WaitFor(Reason_Sync, ticket);
#ifdef MELONADE_DEBUG_TOOLS
    if (isFrameEnd)
        CountFrame();
#endif
    return ticket;
}

void GLThread::WaitFor(Reason reason, u64 ticket) noexcept
{
    if (Done.load(std::memory_order_acquire) >= ticket || IsOwnThread())
        return;

#ifdef MELONADE_DEBUG_TOOLS
    s64 start = NowNs();
#endif
    std::unique_lock lock(Mutex);
    while (Done.load(std::memory_order_relaxed) < ticket)
    {
        WaitedTicket = std::min(WaitedTicket, ticket);
        DoneWake.wait(lock);
    }
#ifdef MELONADE_DEBUG_TOOLS
    s64 waited = NowNs() - start;
    Stats.Waits[reason]++;
    Stats.WaitNs[reason] += waited;
    FrameWaitNs += waited;
#endif
}

void GLThread::ThreadFunc() noexcept
{
    ThreadId.store(std::this_thread::get_id(), std::memory_order_relaxed);
    bool acquired = Acquire();
    {
        std::lock_guard lock(Mutex);
        State = acquired ? Running : Failed;
    }
    DoneWake.notify_all();
    if (!acquired)
        return;

    std::unique_lock lock(Mutex);
    for (u64 ticket = 1;; ticket++)
    {
        WorkWake.wait(lock, [&]() { return Stopping || Queued.load(std::memory_order_relaxed) >= ticket; });
        if (Queued.load(std::memory_order_relaxed) < ticket)
            break;
        lock.unlock();

        Job& job = Jobs[ticket % RingSize];
#ifdef MELONADE_DEBUG_TOOLS
        s64 start = NowNs();
#endif
        job.Func(job.Captures);

#ifdef MELONADE_DEBUG_TOOLS
        s64 end = NowNs();
        lock.lock();
        Stats.Jobs++;
        Stats.BusyNs[job.JobKind] += end - start;
        if (job.FrameEndNs)
        {
            Stats.FrameEnds++;
            Stats.TailNs += end - job.FrameEndNs;
            Stats.MaxTailNs = std::max(Stats.MaxTailNs, end - job.FrameEndNs);
        }
#else
        lock.lock();
#endif
        Done.store(ticket, std::memory_order_release);
        if (ticket >= WaitedTicket)
        {
            WaitedTicket = UINT64_MAX;
            DoneWake.notify_all();
        }
    }
    lock.unlock();

    Release();
}

#ifdef MELONADE_DEBUG_TOOLS
// Logs a GLTHREAD line once a second; docs/code-notes.md of the app says what its fields are.
void GLThread::CountFrame() noexcept
{
    static constexpr const char* reasonNames[Reason_Count] = {
        "vblank", "readback", "render", "shadow2d", "buffers", "target", "state", "frontend", "sync", "park",
    };
    static constexpr const char* kindNames[Kind_Count] = {"render", "blit", "readback", "map", "frame", "other"};

    std::lock_guard lock(Mutex);
    s64 now = NowNs();
    if (Stats.StartNs == 0)
        Stats.StartNs = now;
    Stats.Frames++;
    Stats.SyncFrames += Sync;
    Stats.MaxFrameWaitNs = std::max(Stats.MaxFrameWaitNs, FrameWaitNs);
    FrameWaitNs = 0;
    if (now - Stats.StartNs < 1000000000)
        return;

    double perFrame = 1.0 / Stats.Frames / 1000.0;
    char waits[384], busy[256];
    int waitsLen = 0, busyLen = 0;
    s64 waitNs = 0, busyNs = 0;
    waits[0] = '\0';
    for (int i = 0; i < Reason_Count; i++)
    {
        waitNs += Stats.WaitNs[i];
        if (Stats.Waits[i])
            waitsLen += snprintf(waits + waitsLen, sizeof(waits) - waitsLen, " %s=%.0f:%u", reasonNames[i],
                                 Stats.WaitNs[i] * perFrame, Stats.Waits[i]);
    }
    for (int i = 0; i < Kind_Count; i++)
    {
        busyNs += Stats.BusyNs[i];
        busyLen += snprintf(busy + busyLen, sizeof(busy) - busyLen, " %s=%.0f", kindNames[i], Stats.BusyNs[i] * perFrame);
    }
    Platform::Log(Platform::LogLevel::Info, "GLTHREAD frames=%u sync=%u jobs=%.1f wait_us=%.0f maxwait_us=%.0f [%s ] "
        "busy_us=%.0f [%s ] tail_us=%.0f maxtail_us=%.0f\n",
        Stats.Frames, Stats.SyncFrames, (double)Stats.Jobs / Stats.Frames, waitNs * perFrame, Stats.MaxFrameWaitNs / 1000.0, waits,
        busyNs * perFrame, busy, Stats.FrameEnds ? Stats.TailNs / 1000.0 / Stats.FrameEnds : 0.0, Stats.MaxTailNs / 1000.0);
    Stats = {};
    Stats.StartNs = now;
}
#endif

}
