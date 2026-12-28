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

#include <assert.h>
#include <stdio.h>
#include <string.h>
#include <inttypes.h>
#include "NDS.h"
#include "ARM.h"
#include "NDSCart.h"
#include "GBACart.h"
#include "DMA.h"
#include "FIFO.h"
#include "GPU.h"
#include "SPU.h"
#include "SPI.h"
#include "RTC.h"
#include "Wifi.h"
#include "AREngine.h"
#include "Platform.h"
#include "FreeBIOS.h"
#include "Args.h"
#include "version.h"

#include "DSi.h"
#include "DSi_SPI_TSC.h"
#include "DSi_NWifi.h"
#include "DSi_Camera.h"
#include "DSi_DSP.h"
#include "ARMJIT.h"
#include "ARMJIT_Memory.h"
#include "ARMJIT_LdmStats.h"

namespace melonDS
{
using namespace Platform;

const s32 kMaxIterationCycles = 64;
const s32 kIterationCycleMargin = 8;

void NDS::UpdateNextEventTimestamp()
{
    u64 minEvent = UINT64_MAX;

    u32 mask = SchedListMask;
    while (mask)
    {
        int i = __builtin_ctz(mask);
        if (SchedList[i].Timestamp < minEvent)
            minEvent = SchedList[i].Timestamp;

        mask &= mask - 1;
    }

    NextEventTimestamp = minEvent;
}

u64 NDS::NextTarget()
{
    u64 minEvent = NextEventTimestamp;

    u64 max = SysTimestamp + kMaxIterationCycles;

    if (minEvent < max + kIterationCycleMargin)
        return minEvent;

    return max;
}

// While both CPUs are halted, each slice only moves the timestamps. This skips the full slices
// before the next event and the next timer overflow in one step; the slice edges stay the same.
void NDS::SkipHaltedSlices()
{
    if (ARM9.Halted != 1 || ARM7.Halted != 1 || CPUStop)
        return;
    if (HaltInterrupted(0) || HaltInterrupted(1))
        return;
    if (!GPU.GPU3D.IsIdle())
        return;
    if (ARM9Timestamp != (SysTimestamp << ARM9ClockShift) || ARM7Timestamp != SysTimestamp)
        return;

    // NextTarget gives a full slice while the next event is at least this far away
    const u64 fullSlice = kMaxIterationCycles + kIterationCycleMargin;
    if (NextEventTimestamp <= SysTimestamp)
        return;
    u64 gap = NextEventTimestamp - SysTimestamp;
    // a run always has the next event within a frame (560190 cycles); a gap above 2^30 comes from a damaged state,
    // and RunTimers counts the skipped cycles in an s32
    if (gap < fullSlice || gap > (1ull << 30))
        return;
    s64 slices = (gap - fullSlice) / kMaxIterationCycles + 1;

    // a timer overflow raises its IRQ in the slice where RunTimers sees it, so none may fall in the skipped slices
    for (u32 cpu = 0; cpu < 2; cpu++)
    {
        u32 mask = TimerCheckMask[cpu] & 0xF; // as RunTimers reads it
        while (mask)
        {
            const Timer& timer = Timers[(cpu << 2) + __builtin_ctz(mask)];
            s64 toOverflow = (((1 << 26) - timer.Counter) + (1 << timer.CycleShift) - 1) >> timer.CycleShift;
            s64 cycles = (s64)TimerTimestamp[cpu] + toOverflow - (s64)SysTimestamp;
            if (cycles <= kMaxIterationCycles)
                return;
            slices = std::min(slices, (cycles - 1) / kMaxIterationCycles);

            mask &= mask - 1;
        }
    }

    SysTimestamp += slices * kMaxIterationCycles;
    ARM9Timestamp = SysTimestamp << ARM9ClockShift;
    ARM7Timestamp = SysTimestamp;
    GPU.GPU3D.Timestamp = SysTimestamp;
}

void NDS::RunSystem(u64 timestamp)
{
    SysTimestamp = timestamp;

    if (timestamp < NextEventTimestamp)
        return;

    // the mask is read once: an event that a callback schedules waits for the next call
    u32 mask = SchedListMask;
    while (mask)
    {
        int i = __builtin_ctz(mask);
        SchedEvent& evt = SchedList[i];

        if (evt.Timestamp <= SysTimestamp)
        {
            SchedListMask &= ~(1<<i);

            EventFunc func = evt.Funcs[evt.FuncID];
            func(evt.That, evt.Param);
        }

        mask &= mask - 1;
    }

    UpdateNextEventTimestamp();
}

u64 NDS::NextTargetSleep()
{
    u64 minEvent = UINT64_MAX;

    u32 mask = SchedListMask;
    for (int i = 0; i < Event_MAX; i++)
    {
        if (!mask) break;
        if (i == Event_SPU || i == Event_RTC)
        {
            if (mask & 0x1)
            {
                if (SchedList[i].Timestamp < minEvent)
                    minEvent = SchedList[i].Timestamp;
            }
        }

        mask >>= 1;
    }

    return minEvent;
}

void NDS::RunSystemSleep(u64 timestamp)
{
    u64 offset = timestamp - SysTimestamp;
    SysTimestamp = timestamp;

    u32 mask = SchedListMask;
    for (int i = 0; i < Event_MAX; i++)
    {
        if (!mask) break;
        if (i == Event_RTC)
        {
            if (mask & 0x1)
            {
                SchedEvent& evt = SchedList[i];

                if (evt.Timestamp <= SysTimestamp)
                {
                    SchedListMask &= ~(1<<i);

                    EventFunc func = evt.Funcs[evt.FuncID];
                    func(evt.That, evt.Param);
                }
            }
        }
        else if (mask & 0x1)
        {
            if (SchedList[i].Timestamp <= SysTimestamp)
            {
                SchedList[i].Timestamp += offset;
            }
        }

        mask >>= 1;
    }

    UpdateNextEventTimestamp();
}

template <CPUExecuteMode cpuMode>
u32 NDS::RunFrame()
{
    Current = this;

    FrameStartTimestamp = SysTimestamp;

    GPU.TotalScanlines = 0;

    LagFrameFlag = true;
    bool runFrame = Running && !(CPUStop & CPUStop_Sleep);
    while (Running)
    {
        u64 frametarget = SysTimestamp + 560190;

        if (CPUStop & CPUStop_Sleep)
        {
            // we are running in sleep mode
            // we still need to run the RTC during this mode
            // we also keep outputting audio, so that frontends using audio sync don't skyrocket to 1000+FPS

            while (Running && (SysTimestamp < frametarget))
            {
                u64 target = NextTargetSleep();
                if (target > frametarget)
                    target = frametarget;

                ARM9Timestamp = target << ARM9ClockShift;
                ARM7Timestamp = target;
                TimerTimestamp[0] = target;
                TimerTimestamp[1] = target;
                GPU.GPU3D.Timestamp = target;
                RunSystemSleep(target);

                if (!(CPUStop & CPUStop_Sleep))
                    break;
            }

            if (SysTimestamp >= frametarget)
                GPU.BlankFrame();
        }
        else
        {
            if (cpuMode == CPUExecuteMode::InterpreterGDB)
            {
                ARM9.CheckGdbIncoming();
                ARM7.CheckGdbIncoming();
            }

            if (!(CPUStop & CPUStop_Wakeup))
            {
                GPU.StartFrame();
            }
            CPUStop &= ~CPUStop_Wakeup;

            while (Running && GPU.TotalScanlines==0)
            {
                if constexpr (cpuMode != CPUExecuteMode::InterpreterGDB)
                    SkipHaltedSlices();

                u64 target = NextTarget();
                ARM9Target = target << ARM9ClockShift;
                CurCPU = 0;

                if (CPUStop & CPUStop_GXStall)
                {
                    // GXFIFO stall
                    s32 cycles = GPU.GPU3D.CyclesToRunFor();

                    ARM9Timestamp = std::min(ARM9Target, ARM9Timestamp+(cycles<<ARM9ClockShift));
                }
                else if (CPUStop & CPUStop_DMA9)
                {
                    DMAs[0].Run();
                    if (!(CPUStop & CPUStop_GXStall)) DMAs[1].Run();
                    if (!(CPUStop & CPUStop_GXStall)) DMAs[2].Run();
                    if (!(CPUStop & CPUStop_GXStall)) DMAs[3].Run();
                    if (ConsoleType == 1)
                    {
                        auto& dsi = dynamic_cast<melonDS::DSi&>(*this);
                        dsi.RunNDMAs(0);
                    }
                }
                else
                {
                    ARM9.Execute<cpuMode>();
                }

                RunTimers(0);
                // GPU3D::Run without a call for most slices, where it has nothing to do
                if (GPU.GPU3D.IsIdle())
                    GPU.GPU3D.Timestamp = ARM9Timestamp >> ARM9ClockShift;
                else
                    GPU.GPU3D.RunBusy();

                target = ARM9Timestamp >> ARM9ClockShift;
                CurCPU = 1;

                while (ARM7Timestamp < target)
                {
                    ARM7Target = target; // might be changed by a reschedule

                    if (CPUStop & CPUStop_DMA7)
                    {
                        DMAs[4].Run();
                        DMAs[5].Run();
                        DMAs[6].Run();
                        DMAs[7].Run();
                        if (ConsoleType == 1)
                        {
                            auto& dsi = dynamic_cast<melonDS::DSi&>(*this);
                            dsi.RunNDMAs(1);
                        }
                    }
                    else
                    {
                        ARM7.Execute<cpuMode>();
                    }

                    RunTimers(1);
                }

                RunSystem(target);

                if (CPUStop & CPUStop_Sleep)
                {
                    break;
                }
            }
        }

        if (GPU.TotalScanlines == 0)
            continue;

#ifdef DEBUG_CHECK_DESYNC
        Log(LogLevel::Debug, "[%08X%08X] ARM9=%ld, ARM7=%ld, GPU=%ld\n",
            (u32)(SysTimestamp>>32), (u32)SysTimestamp,
            (ARM9Timestamp>>ARM9ClockShift)-SysTimestamp,
            ARM7Timestamp-SysTimestamp,
            GPU.GPU3D.Timestamp-SysTimestamp);
#endif
        break;
    }

    // The frontend reads framebuffers and saves states between frames, so the 2D thread must be done (FinishFrame may skip its sync).
    GPU.Sync2D();

    // Ensure the last audio samples produced for this frame are available to the frontend immediately
    SPU.BufferAudio();

    // In the context of TASes, frame count is traditionally the primary measure of emulated time,
    // so it needs to be tracked even if NDS is powered off.
    NumFrames++;
    if (LagFrameFlag)
        NumLagFrames++;

#ifdef JIT_ENABLED
    // melonade: the LDMSTATS lines (debug.melonade.ldmstats)
    if (__builtin_expect(LdmStats::Enabled, 0))
        LdmStats::EndFrame();
#endif

    if (Running)
        return GPU.TotalScanlines;
    else
        return 263;
}

u32 NDS::RunFrame()
{
#ifdef JIT_ENABLED
    if (EnableJIT)
        return RunFrame<CPUExecuteMode::JIT>();
    else
#endif
#ifdef GDBSTUB_ENABLED
    if (EnableGDBStub)
    {
        return RunFrame<CPUExecuteMode::InterpreterGDB>();
    } else
#endif
    {
        return RunFrame<CPUExecuteMode::Interpreter>();
    }
}

void NDS::Reschedule(u64 target)
{
    if (CurCPU == 0)
    {
        if (target < (ARM9Target >> ARM9ClockShift))
            ARM9Target = (target << ARM9ClockShift);
    }
    else
    {
        if (target < ARM7Target)
            ARM7Target = target;
    }
}

void NDS::RegisterEventFuncs(u32 id, void* that, const std::initializer_list<EventFunc>& funcs)
{
    SchedEvent& evt = SchedList[id];

    evt.That = that;
    assert(funcs.size() <= MaxEventFunctions);
    int i = 0;
    for (EventFunc func : funcs)
    {
        evt.Funcs[i++] = func;        
    }
}

void NDS::UnregisterEventFuncs(u32 id)
{
    SchedEvent& evt = SchedList[id];

    evt.That = nullptr;
    for (int i = 0; i < MaxEventFunctions; i++)
        evt.Funcs[i] = nullptr;
}

void NDS::ScheduleEvent(u32 id, bool periodic, s32 delay, u32 funcid, u32 param)
{
    if (SchedListMask & (1<<id))
    {
        Log(LogLevel::Debug, "!! EVENT %d ALREADY SCHEDULED\n", id);
        return; 
    }

    SchedEvent& evt = SchedList[id];

    if (periodic)
        evt.Timestamp += delay;
    else
    {
        if (CurCPU == 0)
            evt.Timestamp = (ARM9Timestamp >> ARM9ClockShift) + delay;
        else
            evt.Timestamp = ARM7Timestamp + delay;
    }

    evt.FuncID = funcid;
    evt.Param = param;

    SchedListMask |= (1<<id);
    if (evt.Timestamp < NextEventTimestamp)
        NextEventTimestamp = evt.Timestamp;

    Reschedule(evt.Timestamp);
}

void NDS::CancelEvent(u32 id)
{
    if (!(SchedListMask & (1<<id)))
        return;

    SchedListMask &= ~(1<<id);
    if (SchedList[id].Timestamp == NextEventTimestamp)
        UpdateNextEventTimestamp();
}


void NDS::HandleTimerOverflow(u32 tid)
{
    Timer* timer = &Timers[tid];

    timer->Counter += (timer->Reload << 10);
    if (timer->Cnt & (1<<6))
        SetIRQ(tid >> 2, IRQ_Timer0 + (tid & 0x3));

    if ((tid & 0x3) == 3)
        return;

    for (;;)
    {
        tid++;

        timer = &Timers[tid];

        if ((timer->Cnt & 0x84) != 0x84)
            break;

        timer->Counter += (1 << 10);
        if (!(timer->Counter >> 26))
            break;

        timer->Counter = timer->Reload << 10;
        if (timer->Cnt & (1<<6))
            SetIRQ(tid >> 2, IRQ_Timer0 + (tid & 0x3));

        if ((tid & 0x3) == 3)
            break;
    }
}

void NDS::RunTimer(u32 tid, s32 cycles)
{
    Timer* timer = &Timers[tid];

    timer->Counter += (cycles << timer->CycleShift);
    while (timer->Counter >> 26)
    {
        timer->Counter -= (1 << 26);
        HandleTimerOverflow(tid);
    }
}

void NDS::RunTimers(u32 cpu)
{
    u32 timermask = TimerCheckMask[cpu];
    s32 cycles;

    if (cpu == 0)
        cycles = (ARM9Timestamp >> ARM9ClockShift) - TimerTimestamp[0];
    else
        cycles = ARM7Timestamp - TimerTimestamp[1];

    if (timermask & 0x1) RunTimer((cpu<<2)+0, cycles);
    if (timermask & 0x2) RunTimer((cpu<<2)+1, cycles);
    if (timermask & 0x4) RunTimer((cpu<<2)+2, cycles);
    if (timermask & 0x8) RunTimer((cpu<<2)+3, cycles);

    TimerTimestamp[cpu] += cycles;
}

const s32 TimerPrescaler[4] = {0, 6, 8, 10};

u16 NDS::TimerGetCounter(u32 timer)
{
    RunTimers(timer>>2);
    u32 ret = Timers[timer].Counter;

    return ret >> 10;
}

void NDS::TimerStart(u32 id, u16 cnt)
{
    Timer* timer = &Timers[id];
    u16 curstart = timer->Cnt & (1<<7);
    u16 newstart = cnt & (1<<7);

    RunTimers(id>>2);

    timer->Cnt = cnt;
    timer->CycleShift = 10 - TimerPrescaler[cnt & 0x03];

    if ((!curstart) && newstart)
    {
        timer->Counter = timer->Reload << 10;
    }

    if ((cnt & 0x84) == 0x80)
        TimerCheckMask[id>>2] |= 0x01 << (id&0x3);
    else
        TimerCheckMask[id>>2] &= ~(0x01 << (id&0x3));
}

}
