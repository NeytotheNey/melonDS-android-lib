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


#ifndef GPU_THREADED2D_H
#define GPU_THREADED2D_H

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>
#include "GPU.h"

namespace melonDS
{

// threaded 2D (how it works is explained above GPU::SetThreaded2D)

static constexpr u32 Ring2DSize = 256;

// Per-slot engine flags for the 2D thread's spin; Job2DBatched marks a batched held engine B part.
static constexpr u32 Job2DBatched = 1 << 8;
static constexpr u32 Job2DSpinLess = 1 << 9;
// The last held line queued at line 192: the 2D thread copies the capture's bank for the Blit after it.
static constexpr u32 Job2DKeepsCapture = 1 << 10;
static constexpr u32 Batch2DLines = 16;

// HeldTo2DThread bit 32: after HeldEarlyWaits early waits in the last 8 frames, draw held lines at line 192.
static constexpr u32 HeldEarlyWaits = 2;
static constexpr u32 HeldBackoffFrames = 120;

// Palette and OAM copies that queued jobs read; a new one is made only after a CPU write.
static constexpr u32 PalOAMCopies = 32;

// Spin before sleeping: lines arrive every few dozen microseconds and waking the 2D thread costs a syscall each.
static constexpr u32 Spin2DWorkFrameUs = 100;
static constexpr u32 Spin2DWorkVBlankUs = 10;
// Spin through the frame-end wait: sleeping there cut the emulator thread's clock; the value is untuned.
static constexpr u32 Spin2DSyncUs = 2000;
// Shorter on a GLThread, whose clock doesn't matter as much as the core it would keep busy.
static constexpr u32 Spin2DBlitUs = 100;

// only exists while threaded 2D is on
struct GPU::Threaded2DState
{
    std::unique_ptr<GPU2D::LineJob[]> Jobs = std::make_unique<GPU2D::LineJob[]>(Ring2DSize);
    // What each slot draws: its own job, or with HeldTo2DThread a part of a held job.
    const GPU2D::LineJob* JobPtr[Ring2DSize] {};
    u32 JobEngines[Ring2DSize] {};
    // The thread that last queued a hidden job (HeldTo2DThread bit 16); only it may take hidden jobs back.
    std::thread::id HiddenBy;
    Platform::Thread* Thread = nullptr;
    std::atomic<bool> Stopping {false};

    std::mutex Mutex;
    std::condition_variable WorkWake;   // a job was queued, or the thread should stop
    std::condition_variable SyncWake;   // the sleepers' target count of jobs was drawn

    // Each thread's flag has its own cache line, away from the mutex and condvars both threads write.
    alignas(64) std::atomic<bool> WorkSleeping {false};
    // a count, in case a barrier on another thread (a savestate) ever waits at the same time
    alignas(64) std::atomic<int> SyncSleepers {0};
    // Job count the sleepers wait for (the lowest); only written by sleepers under the mutex.
    std::atomic<u32> SyncTarget {0};

    // Emulator thread only: copies used in turn; PalOAMUntil is the Jobs2DDone count that frees one.
    struct PalOAMCopy
    {
        alignas(u64) u8 Palette[2*1024];
        alignas(u64) u8 OAM[2*1024];
    };
    PalOAMCopy PalOAM[PalOAMCopies];
    u32 PalOAMUntil[PalOAMCopies] {};
    u32 PalOAMCur = 0;
};

}

#endif
