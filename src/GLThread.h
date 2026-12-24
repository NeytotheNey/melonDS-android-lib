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

#ifndef GLTHREAD_H
#define GLTHREAD_H

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <new>
#include <thread>
#include <type_traits>

#include "Platform.h"
#include "types.h"

namespace melonDS
{

// Owns the OpenGL context while it runs, and runs jobs in the order they come from one other thread at a time.
class GLThread
{
public:
    // why a thread waited for the jobs
    enum Reason
    {
        Reason_VBlank,      // line 192 changes the scene the render job reads
        Reason_Readback,    // the display capture's 3D lines
        Reason_Render,      // a render that reads what this thread changes next
        Reason_Shadow2D,    // the GPU 2D shadow draws lines from live 2D memory
        Reason_Buffers,     // a 2D framebuffer, a capture record or a job slot is about to be reused
        Reason_Target,      // the 3D or output size changes, or a program for it is built
        Reason_State,       // reset, savestate, stop, 2D setting changes, or the 3D engine turned off
        Reason_Frontend,    // screenshots, rewind pictures and the frame before
        Reason_Sync,        // a frame where every job is waited for (SetSync)
        Reason_Park,        // the thread stops
        Reason_Count
    };

    enum Kind
    {
        Kind_Render,        // the 3D render
        Kind_Blit,          // the compositor
        Kind_Readback,      // the downscale and the copy to a pixel buffer, and flushes
        Kind_Map,           // the map of that buffer, which can wait for the GPU, and the color conversion
        Kind_Frame,         // the frontend's frame begin and end
        Kind_Other,
        Kind_Count
    };

    // acquire and release make the context current on the thread that calls them, or on none
    GLThread(std::function<bool()> acquire, std::function<void()> release) noexcept;
    ~GLThread();

    // The caller releases the context first; false when the thread didn't start or didn't get it.
    bool Start() noexcept;
    // Runs what's queued, then the thread releases the context and ends.
    void Stop() noexcept;

    // Queues a job and returns its ticket; the job keeps its captures by value, or by reference if the caller waits for it.
    template <typename F>
    u64 Post(Kind kind, F job) noexcept { return Queue(kind, false, job); }
    // Post for a frame's last job, which the debug log counts
    template <typename F>
    u64 PostFrameEnd(F job) noexcept { return Queue(Kind_Frame, true, job); }
    // Queues a job and waits for it, for whatever isn't part of every frame
    template <typename F>
    void Run(Reason reason, F job) noexcept { WaitFor(reason, Queue(Kind_Other, false, job)); }

    // waits for every job, or for those up to a ticket
    void Wait(Reason reason) noexcept { WaitFor(reason, LastTicket()); }
    void WaitFor(Reason reason, u64 ticket) noexcept;
    [[nodiscard]] u64 LastTicket() const noexcept { return Queued.load(std::memory_order_relaxed); }

    // While on, each job is waited for as it's queued, for frames whose jobs share more state with the thread that queues them.
    void SetSync(bool sync) noexcept;

    [[nodiscard]] Platform::Thread* GetThread() const noexcept { return Thread; }

private:
    static constexpr u32 RingSize = 64;
    static constexpr u32 JobBytes = 128;
    struct Job
    {
        void (*Func)(void*);
        alignas(std::max_align_t) u8 Captures[JobBytes];
#ifdef MELONADE_DEBUG_TOOLS
        Kind JobKind;
        s64 FrameEndNs;
#endif
    };

    template <typename F>
    u64 Queue(Kind kind, bool isFrameEnd, F& func) noexcept
    {
        static_assert(sizeof(F) <= JobBytes && std::is_trivially_copyable_v<F>, "a job must fit its slot and need no destructor");
        // a job that queues another, which can't wait for its turn
        if (IsOwnThread())
        {
            func();
            return 0;
        }

        Job& job = NextJob(kind, isFrameEnd);
        new (job.Captures) F(func);
        job.Func = [](void* captures) { (*static_cast<F*>(captures))(); };
        return Publish(isFrameEnd);
    }
    Job& NextJob(Kind kind, bool isFrameEnd) noexcept;
    u64 Publish(bool isFrameEnd) noexcept;
    void ThreadFunc() noexcept;
    [[nodiscard]] bool IsOwnThread() const noexcept { return ThreadId.load(std::memory_order_relaxed) == std::this_thread::get_id(); }

    std::function<bool()> Acquire;
    std::function<void()> Release;
    Platform::Thread* Thread = nullptr;
    std::atomic<std::thread::id> ThreadId {};

    // A slot belongs to the thread that queues until its ticket is in Queued, then to this one until it's in Done.
    Job Jobs[RingSize];
    std::mutex Mutex;
    std::condition_variable WorkWake;
    std::condition_variable DoneWake;
    // jobs queued and done so far, stored under Mutex
    std::atomic<u64> Queued {0};
    std::atomic<u64> Done {0};
    // the lowest ticket a thread sleeps for, so other jobs don't wake it
    u64 WaitedTicket = UINT64_MAX;
    bool Stopping = false;
    enum { Starting, Running, Failed } State = Starting;
    // only for the thread that queues
    bool Sync = false;

#ifdef MELONADE_DEBUG_TOOLS
    void CountFrame() noexcept;

    // the GLTHREAD log, under Mutex, zeroed with every line
    struct
    {
        s64 StartNs = 0;
        u32 Frames = 0, SyncFrames = 0;
        u32 Jobs = 0;
        u32 Waits[Reason_Count] {};
        s64 WaitNs[Reason_Count] {};
        s64 MaxFrameWaitNs = 0;
        s64 BusyNs[Kind_Count] {};
        u32 FrameEnds = 0;
        s64 TailNs = 0, MaxTailNs = 0;
    } Stats;
    s64 FrameWaitNs = 0;
#endif
};

}

#endif
