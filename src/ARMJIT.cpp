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

#include "ARMJIT.h"
#include "ARMJIT_Memory.h"
#include "ARMJIT_LdmStats.h"
#include <string.h>
#include <assert.h>
#include <stdarg.h>
#include <stdio.h>
#include <algorithm>
#include <chrono>
#include <unordered_map>

#define XXH_STATIC_LINKING_ONLY
#include "xxhash/xxhash.h"

#include "Platform.h"

#include "ARMJIT_Internal.h"
#include "ARMJIT_Memory.h"
#include "ARMJIT_Compiler.h"
#include "ARMJIT_Global.h"

#include "ARMInterpreter_ALU.h"
#include "ARMInterpreter_LoadStore.h"
#include "ARMInterpreter_Branch.h"
#include "ARMInterpreter.h"

#include "DSi.h"
#include "GPU.h"
#include "GPU3D.h"
#include "SPU.h"
#include "Wifi.h"
#include "NDSCart.h"
#include "Platform.h"
#include "ARMJIT_x64/ARMJIT_Offsets.h"

namespace melonDS
{
using Platform::Log;
using Platform::LogLevel;

static_assert(offsetof(ARM, CPSR) == ARM_CPSR_offset, "");
static_assert(offsetof(ARM, Cycles) == ARM_Cycles_offset, "");
static_assert(offsetof(ARM, StopExecution) == ARM_StopExecution_offset, "");


#define JIT_DEBUGPRINT(msg, ...)
//#define JIT_DEBUGPRINT(msg, ...) Platform::Log(Platform::LogLevel::Debug, msg, ## __VA_ARGS__)

const u32 CodeRegionSizes[ARMJIT_Memory::memregions_Count] =
{
    0,
    ITCMPhysicalSize,
    0,
    ARM9BIOSSize,
    MainRAMMaxSize,
    SharedWRAMSize,
    0,
    0x100000,
    ARM7BIOSSize,
    ARM7WRAMSize,
    0,
    0,
    0x40000,
    0x10000,
    0x10000,
    NWRAMSize,
    NWRAMSize,
    NWRAMSize,
};

u32 ARMJIT::LocaliseCodeAddress(u32 num, u32 addr) const noexcept
{
    int region = num == 0
        ? Memory.ClassifyAddress9(addr)
        : Memory.ClassifyAddress7(addr);

    if (CodeMemRegions[region])
        return Memory.LocaliseAddress(region, num, addr);
    return 0;
}

template <typename T, int ConsoleType>
T SlowRead9(u32 addr, ARMv5* cpu)
{
    u32 offset = addr & 0x3;
    addr &= ~(sizeof(T) - 1);

    T val;
    if (addr < cpu->ITCMSize)
        val = *(T*)&cpu->ITCM[addr & 0x7FFF];
    else if ((addr & cpu->DTCMMask) == cpu->DTCMBase)
        val = *(T*)&cpu->DTCM[addr & 0x3FFF];
    else if (std::is_same<T, u32>::value)
        val = NDS::Current->ARM9Read32(addr);
    else if (std::is_same<T, u16>::value)
        val = NDS::Current->ARM9Read16(addr);
    else
        val = NDS::Current->ARM9Read8(addr);

    if (std::is_same<T, u32>::value)
        return ROR(val, offset << 3);
    else
        return val;
}

template <typename T, int ConsoleType>
T SlowRead7(u32 addr)
{
    u32 offset = addr & 0x3;
    addr &= ~(sizeof(T) - 1);

    T val;
    if (std::is_same<T, u32>::value)
        val = NDS::Current->ARM7Read32(addr);
    else if (std::is_same<T, u16>::value)
        val = NDS::Current->ARM7Read16(addr);
    else
        val = NDS::Current->ARM7Read8(addr);

    if (std::is_same<T, u32>::value)
        return ROR(val, offset << 3);
    else
        return val;
}

template <typename T, int ConsoleType>
void SlowWrite9(u32 addr, ARMv5* cpu, u32 val)
{
    addr &= ~(sizeof(T) - 1);

    if (addr < cpu->ITCMSize)
    {
        cpu->NDS.JIT.CheckAndInvalidate<0, ARMJIT_Memory::memregion_ITCM>(addr);
        *(T*)&cpu->ITCM[addr & 0x7FFF] = val;
    }
    else if ((addr & cpu->DTCMMask) == cpu->DTCMBase)
    {
        *(T*)&cpu->DTCM[addr & 0x3FFF] = val;
    }
    else if (std::is_same<T, u32>::value)
    {
        NDS::Current->ARM9Write32(addr, val);
    }
    else if (std::is_same<T, u16>::value)
    {
        NDS::Current->ARM9Write16(addr, val);
    }
    else
    {
        NDS::Current->ARM9Write8(addr, val);
    }
}

template <typename T, int ConsoleType>
void SlowWrite7(u32 addr, u32 val)
{
    addr &= ~(sizeof(T) - 1);

    if (std::is_same<T, u32>::value)
        NDS::Current->ARM7Write32(addr, val);
    else if (std::is_same<T, u16>::value)
        NDS::Current->ARM7Write16(addr, val);
    else
        NDS::Current->ARM7Write8(addr, val);
}

namespace LdmStats
{

bool Enabled = false;

namespace
{

// The JIT's memory regions, with VRAM split by mapping and palette, OAM and GBA slot out of memregion_Other.
enum
{
    Region_Main,
    Region_DTCM,
    Region_ITCM,
    Region_SWRAM,
    Region_WRAM7,
    Region_NWRAM,
    Region_IO,
    Region_Wifi,
    Region_VRAMLCDC,
    Region_VRAMABG,
    Region_VRAMBBG,
    Region_VRAMAOBJ,
    Region_VRAMBOBJ,
    Region_VRAM7,
    Region_Palette,
    Region_OAM,
    Region_BIOS,
    Region_GBA,
    Region_Other,
    Region_Count
};

const char* const RegionNames[Region_Count] =
{
    "main", "dtcm", "itcm", "swram", "wram7", "nwram", "io", "wifi",
    "vlcdc", "vabg", "vbbg", "vaobj", "vbobj", "vram7", "pal", "oam", "bios", "gba", "other"
};

const char* const StreamNames[4] = { "9r", "9w", "7r", "7w" };

const char* const OutcomeNames[Compile_Count] =
{
    "fast", "fastcond", "fastthumb", "single", "nofastmem", "ldmfast", "user", "region"
};

struct Stream
{
    u64 Calls, Words, NoFast, Patched, Cross;
    u64 RegionCalls[Region_Count], RegionWords[Region_Count];
};

// since the last LDMSTATS lines, by stream (num * 2 + write)
struct Counters
{
    Stream Run[4];
    u64 Compiled[4][Compile_Count];
    u64 SlowRegions[4][Region_Count];
    u64 Patches[4];
    u64 SinglePatches;
};

Counters Counts {};
s64 PeriodStartNs = 0;

s64 NowNs()
{
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

int ClassifyRegion(NDS& nds, u32 num, u32 addr)
{
    ARMJIT_Memory& memory = nds.JIT.Memory;
    switch (num == 0 ? memory.ClassifyAddress9(addr) : memory.ClassifyAddress7(addr))
    {
    case ARMJIT_Memory::memregion_MainRAM: return Region_Main;
    case ARMJIT_Memory::memregion_DTCM: return Region_DTCM;
    case ARMJIT_Memory::memregion_ITCM: return Region_ITCM;
    case ARMJIT_Memory::memregion_SharedWRAM: return Region_SWRAM;
    case ARMJIT_Memory::memregion_WRAM7: return Region_WRAM7;
    case ARMJIT_Memory::memregion_NewSharedWRAM_A:
    case ARMJIT_Memory::memregion_NewSharedWRAM_B:
    case ARMJIT_Memory::memregion_NewSharedWRAM_C: return Region_NWRAM;
    case ARMJIT_Memory::memregion_IO9:
    case ARMJIT_Memory::memregion_IO7: return Region_IO;
    case ARMJIT_Memory::memregion_Wifi: return Region_Wifi;
    case ARMJIT_Memory::memregion_VRAM:
        switch (addr & 0x00E00000)
        {
        case 0x00000000: return Region_VRAMABG;
        case 0x00200000: return Region_VRAMBBG;
        case 0x00400000: return Region_VRAMAOBJ;
        case 0x00600000: return Region_VRAMBOBJ;
        default: return Region_VRAMLCDC;
        }
    case ARMJIT_Memory::memregion_VWRAM: return Region_VRAM7;
    case ARMJIT_Memory::memregion_BIOS9:
    case ARMJIT_Memory::memregion_BIOS7:
    case ARMJIT_Memory::memregion_BIOS9DSi:
    case ARMJIT_Memory::memregion_BIOS7DSi: return Region_BIOS;
    default: break;
    }

    // memregion_Other
    switch (addr >> 24)
    {
    case 0x05: return num == 0 ? Region_Palette : Region_Other;
    case 0x07: return num == 0 ? Region_OAM : Region_Other;
    case 0x08:
    case 0x09:
    case 0x0A: return Region_GBA;
    default: return Region_Other;
    }
}

// one log line, cut short rather than overrun (the app's log lines are 1024 bytes at most)
struct LineBuffer
{
    char Text[1000];
    int Length = 0;

    LineBuffer() { Text[0] = '\0'; }

    void Add(const char* format, ...)
    {
        if (Length >= (int)sizeof(Text) - 1)
            return;
        va_list args;
        va_start(args, format);
        int written = vsnprintf(Text + Length, sizeof(Text) - Length, format, args);
        va_end(args);
        if (written > 0)
            Length = std::min(Length + written, (int)sizeof(Text) - 1);
    }
};

unsigned long long ULL(u64 value) { return value; }

void AddRunStream(LineBuffer& line, int index)
{
    const Stream& stream = Counts.Run[index];
    line.Add(" %s=%llu/%llu", StreamNames[index], ULL(stream.Calls), ULL(stream.Words));
#if defined(__aarch64__)
    if (stream.Calls)
        line.Add(",nofast=%llu,patched=%llu", ULL(stream.NoFast), ULL(stream.Patched));
#endif
    if (stream.Cross)
        line.Add(",cross=%llu", ULL(stream.Cross));
    for (int region = 0; region < Region_Count; region++)
    {
        if (stream.RegionCalls[region])
            line.Add(",%s=%llu/%llu", RegionNames[region], ULL(stream.RegionCalls[region]), ULL(stream.RegionWords[region]));
    }
}

}

void SetEnabled(bool enabled) noexcept
{
    Enabled = enabled;
    Counts = {};
    PeriodStartNs = NowNs();
}

void NoteTransfer(u32 num, bool write, u32 addr, u32 words, const void* returnAddress) noexcept
{
    NDS& nds = *NDS::Current;
    addr &= ~0x3;
    Stream& stream = Counts.Run[num * 2 + write];
    int region = ClassifyRegion(nds, num, addr);
    stream.Calls++;
    stream.Words += words;
    stream.RegionCalls[region]++;
    stream.RegionWords[region] += words;
    if (words > 1 && ClassifyRegion(nds, num, addr + (words - 1) * 4) != region)
        stream.Cross++;
#if defined(__aarch64__)
    // A fast-path block transfer's slow path sits in the second code region, reached after RewriteMemAccess.
    if (nds.JIT.JITCompiler.IsOutOfLineCode(returnAddress))
        stream.Patched++;
    else
        stream.NoFast++;
#else
    (void)returnAddress;
#endif
}

void NoteCompile(u32 num, bool store, int outcome, u32 predictedAddr) noexcept
{
    u32 index = num * 2 + store;
    Counts.Compiled[index][outcome]++;
    if (outcome == Compile_Region)
        Counts.SlowRegions[index][ClassifyRegion(*NDS::Current, num, predictedAddr)]++;
}

void NotePatch(int block) noexcept
{
    if (block < 0)
        Counts.SinglePatches++;
    else
        Counts.Patches[block]++;
}

void EndFrame() noexcept
{
    s64 now = NowNs();
    s64 elapsed = now - PeriodStartNs;
    if (elapsed < 5000000000LL)
        return;
    PeriodStartNs = now;
    double secs = elapsed / 1e9;

    LineBuffer run9, run7;
    AddRunStream(run9, 0);
    AddRunStream(run9, 1);
    AddRunStream(run7, 2);
    AddRunStream(run7, 3);
    // one line, or one per CPU when that gets too long for the log
    if (run9.Length + run7.Length < 900)
        Log(LogLevel::Info, "LDMSTATS run secs=%.1f%s%s\n", secs, run9.Text, run7.Text);
    else
    {
        Log(LogLevel::Info, "LDMSTATS run secs=%.1f%s%s\n", secs, run9.Text, "");
        Log(LogLevel::Info, "LDMSTATS run secs=%.1f%s%s\n", secs, "", run7.Text);
    }

    LineBuffer jit;
    for (int index = 0; index < 4; index++)
    {
        jit.Add(" %s=", StreamNames[index]);
        bool any = false;
        for (int outcome = 0; outcome < Compile_Count; outcome++)
        {
            if (!Counts.Compiled[index][outcome])
                continue;
            jit.Add("%s%s:%llu", any ? "," : "", OutcomeNames[outcome], ULL(Counts.Compiled[index][outcome]));
            any = true;
        }
        if (!any)
            jit.Add("0");
    }
    for (int index = 0; index < 4; index++)
    {
        bool any = false;
        for (int region = 0; region < Region_Count; region++)
        {
            if (!Counts.SlowRegions[index][region])
                continue;
            if (!any)
                jit.Add(" %s.rgn=", StreamNames[index]);
            jit.Add("%s%s:%llu", any ? "," : "", RegionNames[region], ULL(Counts.SlowRegions[index][region]));
            any = true;
        }
    }
    jit.Add(" patch=9r:%llu,9w:%llu,7r:%llu,7w:%llu,single:%llu", ULL(Counts.Patches[0]), ULL(Counts.Patches[1]),
            ULL(Counts.Patches[2]), ULL(Counts.Patches[3]), ULL(Counts.SinglePatches));
    Log(LogLevel::Info, "LDMSTATS jit secs=%.1f%s\n", secs, jit.Text);

    Counts = {};
}

}

// Direct host-memory block transfer when all words are in one plain region; false means nothing was done.
template <bool Write, int ConsoleType>
bool DirectBlockTransfer9(u32 addr, u64* data, u32 num, ARMv5* cpu)
{
    if (num == 0)
        return false;
    u32 bytes = num * 4;
    u32 last = addr + bytes - 4;
    if (last < addr)
        return false;

    // ITCM comes first, as in SlowRead9/SlowWrite9: any word below ITCMSize is ITCM
    if (last < cpu->ITCMSize)
    {
        u32 offset = addr & 0x7FFF;
        if (offset + bytes > 0x8000)
            return false;
        u8* mem = &cpu->ITCM[offset];
        for (u32 i = 0; i < num; i++)
        {
            if (Write)
            {
                cpu->NDS.JIT.CheckAndInvalidate<0, ARMJIT_Memory::memregion_ITCM>(addr + i * 4);
                *(u32*)&mem[i * 4] = (u32)data[i];
            }
            else
                data[i] = *(u32*)&mem[i * 4];
        }
        return true;
    }
    if (addr < cpu->ITCMSize)
        return false;

    // DTCM is one aligned block; when off (base FFFFFFFF, mask 0) no aligned address matches.
    u32 dtcmStart = cpu->DTCMBase;
    u32 dtcmEnd = cpu->DTCMBase | ~cpu->DTCMMask;
    if (addr >= dtcmStart && last <= dtcmEnd)
    {
        u32 offset = addr & 0x3FFF;
        if (offset + bytes > 0x4000)
            return false;
        u8* mem = &cpu->DTCM[offset];
        // SlowWrite9 invalidates nothing for DTCM (no code runs from it)
        for (u32 i = 0; i < num; i++)
        {
            if (Write)
                *(u32*)&mem[i * 4] = (u32)data[i];
            else
                data[i] = *(u32*)&mem[i * 4];
        }
        return true;
    }
    if (addr <= dtcmEnd && last >= dtcmStart)
        return false;

    // Main RAM is accessed at MainRAM[addr & MainRAMMask], invalidating code first on writes.
    if ((addr >> 24) != 0x02 || (last >> 24) != 0x02)
        return false;
    // DSi::ARM9Read32's region lock hack reads FFFFFFFF there
    if (ConsoleType == 1 && !Write && addr <= 0x02FE71B0 && last >= 0x02FE71B0)
        return false;
    NDS& nds = *NDS::Current;
    u32 offset = addr & nds.MainRAMMask;
    if (offset + bytes > nds.MainRAMMask + 1)
        return false;
    u8* mem = &nds.MainRAM[offset];
    for (u32 i = 0; i < num; i++)
    {
        if (Write)
        {
            nds.JIT.CheckAndInvalidate<0, ARMJIT_Memory::memregion_MainRAM>(addr + i * 4);
            *(u32*)&mem[i * 4] = (u32)data[i];
        }
        else
            data[i] = *(u32*)&mem[i * 4];
    }
    return true;
}

template <bool Write, int ConsoleType>
bool DirectBlockTransfer7(u32 addr, u64* data, u32 num)
{
    if (num == 0)
        return false;
    u32 bytes = num * 4;
    u32 last = addr + bytes - 4;
    if (last < addr)
        return false;

    NDS& nds = *NDS::Current;
    u8* mem;
    u32 offset;
    int region;
    if ((addr >> 24) == 0x02 && (last >> 24) == 0x02)
    {
        // main RAM: NDS::ARM7Read32/ARM7Write32 (the DSi ones pass 0x02xxxxxx on to them) use MainRAM[addr & MainRAMMask]
        offset = addr & nds.MainRAMMask;
        if (offset + bytes > nds.MainRAMMask + 1)
            return false;
        mem = &nds.MainRAM[offset];
        region = ARMJIT_Memory::memregion_MainRAM;
    }
    else if (ConsoleType == 0 && (addr & 0xFF800000) == 0x03800000 && (last & 0xFF800000) == 0x03800000)
    {
        // ARM7 WRAM and its mirrors; the DSi takes the per-word path as its shared WRAM can be mapped over it.
        offset = addr & (ARM7WRAMSize - 1);
        if (offset + bytes > ARM7WRAMSize)
            return false;
        mem = &nds.ARM7WRAM[offset];
        region = ARMJIT_Memory::memregion_WRAM7;
    }
    else
        return false;

    for (u32 i = 0; i < num; i++)
    {
        if (Write)
        {
            if (region == ARMJIT_Memory::memregion_MainRAM)
                nds.JIT.CheckAndInvalidate<1, ARMJIT_Memory::memregion_MainRAM>(addr + i * 4);
            else
                nds.JIT.CheckAndInvalidate<1, ARMJIT_Memory::memregion_WRAM7>(addr + i * 4);
            *(u32*)&mem[i * 4] = (u32)data[i];
        }
        else
            data[i] = *(u32*)&mem[i * 4];
    }
    return true;
}

template <bool Write, int ConsoleType>
void SlowBlockTransfer9(u32 addr, u64* data, u32 num, ARMv5* cpu)
{
    if (__builtin_expect(LdmStats::Enabled, 0))
        LdmStats::NoteTransfer(0, Write, addr, num, __builtin_return_address(0));

    addr &= ~0x3;
    if (cpu->NDS.JIT.DirectBlockTransfersEnabled() && DirectBlockTransfer9<Write, ConsoleType>(addr, data, num, cpu))
        return;
    for (u32 i = 0; i < num; i++)
    {
        if (Write)
            SlowWrite9<u32, ConsoleType>(addr, cpu, data[i]);
        else
            data[i] = SlowRead9<u32, ConsoleType>(addr, cpu);
        addr += 4;
    }
}

template <bool Write, int ConsoleType>
void SlowBlockTransfer7(u32 addr, u64* data, u32 num)
{
    if (__builtin_expect(LdmStats::Enabled, 0))
        LdmStats::NoteTransfer(1, Write, addr, num, __builtin_return_address(0));

    addr &= ~0x3;
    if (NDS::Current->JIT.DirectBlockTransfersEnabled() && DirectBlockTransfer7<Write, ConsoleType>(addr, data, num))
        return;
    for (u32 i = 0; i < num; i++)
    {
        if (Write)
            SlowWrite7<u32, ConsoleType>(addr, data[i]);
        else
            data[i] = SlowRead7<u32, ConsoleType>(addr);
        addr += 4;
    }
}

#define INSTANTIATE_SLOWMEM(consoleType) \
    template void SlowWrite9<u32, consoleType>(u32, ARMv5*, u32); \
    template void SlowWrite9<u16, consoleType>(u32, ARMv5*, u32); \
    template void SlowWrite9<u8, consoleType>(u32, ARMv5*, u32); \
    \
    template u32 SlowRead9<u32, consoleType>(u32, ARMv5*); \
    template u16 SlowRead9<u16, consoleType>(u32, ARMv5*); \
    template u8 SlowRead9<u8, consoleType>(u32, ARMv5*); \
    \
    template void SlowWrite7<u32, consoleType>(u32, u32); \
    template void SlowWrite7<u16, consoleType>(u32, u32); \
    template void SlowWrite7<u8, consoleType>(u32, u32); \
    \
    template u32 SlowRead7<u32, consoleType>(u32); \
    template u16 SlowRead7<u16, consoleType>(u32); \
    template u8 SlowRead7<u8, consoleType>(u32); \
    \
    template void SlowBlockTransfer9<false, consoleType>(u32, u64*, u32, ARMv5*); \
    template void SlowBlockTransfer9<true, consoleType>(u32, u64*, u32, ARMv5*); \
    template void SlowBlockTransfer7<false, consoleType>(u32 addr, u64* data, u32 num); \
    template void SlowBlockTransfer7<true, consoleType>(u32 addr, u64* data, u32 num); \

INSTANTIATE_SLOWMEM(0)
INSTANTIATE_SLOWMEM(1)

ARMJIT::~ARMJIT() noexcept
{
    JitEnableWrite();
    ResetBlockCache();
}

void ARMJIT::Reset() noexcept
{
    JitEnableWrite();
    ResetBlockCache();

    Memory.Reset();

    // a savestate load can change the memory under a CPU that stays in its lookup window
    NDS.ARM9.FastBlockLookupSize = 0;
    NDS.ARM7.FastBlockLookupSize = 0;
}

void FloodFillSetFlags(FetchedInstr instrs[], int start, u8 flags)
{
    for (int j = start; j >= 0; j--)
    {
        u8 match = instrs[j].Info.WriteFlags & flags;
        u8 matchMaybe = (instrs[j].Info.WriteFlags >> 4) & flags;
        if (matchMaybe) // writes flags maybe
            instrs[j].SetFlags |= matchMaybe;
        if (match)
        {
            instrs[j].SetFlags |= match;
            flags &= ~match;
            if (!flags)
                return;
        }
    }
}

bool DecodeLiteral(bool thumb, const FetchedInstr& instr, u32& addr)
{
    if (!thumb)
    {
        switch (instr.Info.Kind)
        {
        case ARMInstrInfo::ak_LDR_IMM:
        case ARMInstrInfo::ak_LDRB_IMM:
            addr = (instr.Addr + 8) + ((instr.Instr & 0xFFF) * (instr.Instr & (1 << 23) ? 1 : -1));
            return true;
        case ARMInstrInfo::ak_LDRH_IMM:
        case ARMInstrInfo::ak_LDRSB_IMM:
        case ARMInstrInfo::ak_LDRSH_IMM:
            addr = (instr.Addr + 8) + (((instr.Instr & 0xF00) >> 4 | (instr.Instr & 0xF)) * (instr.Instr & (1 << 23) ? 1 : -1));
            return true;
        default:
            break;
        }
    }
    else if (instr.Info.Kind == ARMInstrInfo::tk_LDR_PCREL)
    {
        addr = ((instr.Addr + 4) & ~0x2) + ((instr.Instr & 0xFF) << 2);
        return true;
    }

    JIT_DEBUGPRINT("Literal %08x %x not recognised %d\n", instr.Instr, instr.Addr, instr.Info.Kind);
    return false;
}

bool DecodeBranch(bool thumb, const FetchedInstr& instr, u32& cond, bool hasLink, u32 lr, bool& link,
    u32& linkAddr, u32& targetAddr)
{
    if (thumb)
    {
        u32 r15 = instr.Addr + 4;
        cond = 0xE;

        link = instr.Info.Kind == ARMInstrInfo::tk_BL_LONG;
        linkAddr = instr.Addr + 4;

        if (instr.Info.Kind == ARMInstrInfo::tk_BL_LONG && !(instr.Instr & (1 << 12)))
        {
            targetAddr = r15 + ((s32)((instr.Instr & 0x7FF) << 21) >> 9);
            targetAddr += ((instr.Instr >> 16) & 0x7FF) << 1;
            return true;
        }
        else if (instr.Info.Kind == ARMInstrInfo::tk_B)
        {
            s32 offset = (s32)((instr.Instr & 0x7FF) << 21) >> 20;
            targetAddr = r15 + offset;
            return true;
        }
        else if (instr.Info.Kind == ARMInstrInfo::tk_BCOND)
        {
            cond = (instr.Instr >> 8) & 0xF;
            s32 offset = (s32)(instr.Instr << 24) >> 23;
            targetAddr = r15 + offset;
            return true;
        }
        else if (hasLink && instr.Info.Kind == ARMInstrInfo::tk_BX && instr.A_Reg(3) == 14)
        {
            JIT_DEBUGPRINT("returning!\n");
            targetAddr = lr;
            return true;
        }
    }
    else
    {
        link = instr.Info.Kind == ARMInstrInfo::ak_BL;
        linkAddr = instr.Addr + 4;

        cond = instr.Cond();
        if (instr.Info.Kind == ARMInstrInfo::ak_BL
            || instr.Info.Kind == ARMInstrInfo::ak_B)
        {
            s32 offset = (s32)(instr.Instr << 8) >> 6;
            u32 r15 = instr.Addr + 8;
            targetAddr = r15 + offset;
            return true;
        }
        else if (hasLink && instr.Info.Kind == ARMInstrInfo::ak_BX && instr.A_Reg(0) == 14)
        {
            JIT_DEBUGPRINT("returning!\n");
            targetAddr = lr;
            return true;
        }
    }
    return false;
}

bool IsIdleLoop(bool thumb, FetchedInstr* instrs, int instrsCount)
{
    // see https://github.com/dolphin-emu/dolphin/blob/master/Source/Core/Core/PowerPC/PPCAnalyst.cpp#L678
    // it basically checks if one iteration of a loop depends on another
    // the rules are quite simple

    JIT_DEBUGPRINT("checking potential idle loop\n");
    u16 regsWrittenTo = 0;
    u16 regsDisallowedToWrite = 0;
    for (int i = 0; i < instrsCount; i++)
    {
        JIT_DEBUGPRINT("instr %d %08x regs(%x %x) %x %x\n", i, instrs[i].Instr, instrs[i].Info.DstRegs, instrs[i].Info.SrcRegs, regsWrittenTo, regsDisallowedToWrite);
        if (instrs[i].Info.SpecialKind == ARMInstrInfo::special_WriteMem)
            return false;
        if (!thumb && instrs[i].Info.Kind >= ARMInstrInfo::ak_MSR_IMM && instrs[i].Info.Kind <= ARMInstrInfo::ak_MRC)
            return false;
        if (i < instrsCount - 1 && instrs[i].Info.Branches())
            return false;

        u16 srcRegs = instrs[i].Info.SrcRegs & ~(1 << 15);
        u16 dstRegs = instrs[i].Info.DstRegs & ~(1 << 15);

        regsDisallowedToWrite |= srcRegs & ~regsWrittenTo;

        if (dstRegs & regsDisallowedToWrite)
            return false;
        regsWrittenTo |= dstRegs;
    }
    return true;
}

typedef void (*InterpreterFunc)(ARM* cpu);

void NOP(ARM* cpu) {}

#define F(x) &ARMInterpreter::A_##x
#define F_ALU(name, s) \
    F(name##_REG_LSL_IMM##s), F(name##_REG_LSR_IMM##s), F(name##_REG_ASR_IMM##s), F(name##_REG_ROR_IMM##s), \
    F(name##_REG_LSL_REG##s), F(name##_REG_LSR_REG##s), F(name##_REG_ASR_REG##s), F(name##_REG_ROR_REG##s), F(name##_IMM##s)
#define F_MEM_WB(name) \
    F(name##_REG_LSL), F(name##_REG_LSR), F(name##_REG_ASR), F(name##_REG_ROR), F(name##_IMM), \
    F(name##_POST_REG_LSL), F(name##_POST_REG_LSR), F(name##_POST_REG_ASR), F(name##_POST_REG_ROR), F(name##_POST_IMM)
#define F_MEM_HD(name) \
    F(name##_REG), F(name##_IMM), F(name##_POST_REG), F(name##_POST_IMM)
InterpreterFunc InterpretARM[ARMInstrInfo::ak_Count] =
{
    F_ALU(AND,), F_ALU(AND,_S),
    F_ALU(EOR,), F_ALU(EOR,_S),
    F_ALU(SUB,), F_ALU(SUB,_S),
    F_ALU(RSB,), F_ALU(RSB,_S),
    F_ALU(ADD,), F_ALU(ADD,_S),
    F_ALU(ADC,), F_ALU(ADC,_S),
    F_ALU(SBC,), F_ALU(SBC,_S),
    F_ALU(RSC,), F_ALU(RSC,_S),
    F_ALU(ORR,), F_ALU(ORR,_S),
    F_ALU(MOV,), F_ALU(MOV,_S),
    F_ALU(BIC,), F_ALU(BIC,_S),
    F_ALU(MVN,), F_ALU(MVN,_S),
    F_ALU(TST,),
    F_ALU(TEQ,),
    F_ALU(CMP,),
    F_ALU(CMN,),

    F(MUL), F(MLA), F(UMULL), F(UMLAL), F(SMULL), F(SMLAL), F(SMLAxy), F(SMLAWy), F(SMULWy), F(SMLALxy), F(SMULxy),
    F(CLZ), F(QADD), F(QSUB), F(QDADD), F(QDSUB),

    F_MEM_WB(STR),
    F_MEM_WB(STRB),
    F_MEM_WB(LDR),
    F_MEM_WB(LDRB),

    F_MEM_HD(STRH),
    F_MEM_HD(LDRD),
    F_MEM_HD(STRD),
    F_MEM_HD(LDRH),
    F_MEM_HD(LDRSB),
    F_MEM_HD(LDRSH),

    F(SWP), F(SWPB),
    F(LDM), F(STM),

    F(B), F(BL), F(BLX_IMM), F(BX), F(BLX_REG),
    F(UNK), F(MSR_IMM), F(MSR_REG), F(MRS), F(MCR), F(MRC), F(SVC),
    NOP
};
#undef F_ALU
#undef F_MEM_WB
#undef F_MEM_HD
#undef F

void T_BL_LONG(ARM* cpu)
{
    ARMInterpreter::T_BL_LONG_1(cpu);
    cpu->R[15] += 2;
    ARMInterpreter::T_BL_LONG_2(cpu);
}

#define F(x) ARMInterpreter::T_##x
InterpreterFunc InterpretTHUMB[ARMInstrInfo::tk_Count] =
{
    F(LSL_IMM), F(LSR_IMM), F(ASR_IMM),
    F(ADD_REG_), F(SUB_REG_), F(ADD_IMM_), F(SUB_IMM_),
    F(MOV_IMM), F(CMP_IMM), F(ADD_IMM), F(SUB_IMM),
    F(AND_REG), F(EOR_REG), F(LSL_REG), F(LSR_REG), F(ASR_REG),
    F(ADC_REG), F(SBC_REG), F(ROR_REG), F(TST_REG), F(NEG_REG),
    F(CMP_REG), F(CMN_REG), F(ORR_REG), F(MUL_REG), F(BIC_REG), F(MVN_REG),
    F(ADD_HIREG), F(CMP_HIREG), F(MOV_HIREG),
    F(ADD_PCREL), F(ADD_SPREL), F(ADD_SP),
    F(LDR_PCREL), F(STR_REG), F(STRB_REG), F(LDR_REG), F(LDRB_REG), F(STRH_REG),
    F(LDRSB_REG), F(LDRH_REG), F(LDRSH_REG), F(STR_IMM), F(LDR_IMM), F(STRB_IMM),
    F(LDRB_IMM), F(STRH_IMM), F(LDRH_IMM), F(STR_SPREL), F(LDR_SPREL),
    F(PUSH), F(POP), F(LDMIA), F(STMIA),
    F(BCOND), F(BX), F(BLX_REG), F(B), F(BL_LONG_1), F(BL_LONG_2),
    F(UNK), F(SVC),
    T_BL_LONG // BL_LONG psudo opcode
};
#undef F

ARMJIT::ARMJIT(melonDS::NDS& nds, std::optional<JITArgs> jit) noexcept : 
        NDS(nds),
        Memory(nds),
        JITCompiler(nds),
        MaxBlockSize(jit.has_value() ? std::clamp(jit->MaxBlockSize, 1u, 32u) : 32),
        LiteralOptimizations(jit.has_value() ? jit->LiteralOptimizations : false),
        BranchOptimizations(jit.has_value() ? jit->BranchOptimizations : false),
        FastMemory((jit.has_value() ? jit->FastMemory : false) && ARMJIT_Memory::IsFastMemSupported())
{
    // In DS mode main RAM is 4 MB (NDS::Reset's MainRAMMask), and the DSi BIOS and NWRAM regions never come up.
    u32 regionSizes[ARMJIT_Memory::memregions_Count];
    std::copy_n(CodeRegionSizes, ARMJIT_Memory::memregions_Count, regionSizes);
    if (nds.ConsoleType == 0)
    {
        regionSizes[ARMJIT_Memory::memregion_MainRAM] = 0x400000;
        regionSizes[ARMJIT_Memory::memregion_BIOS9DSi] = 0;
        regionSizes[ARMJIT_Memory::memregion_BIOS7DSi] = 0;
        regionSizes[ARMJIT_Memory::memregion_NewSharedWRAM_A] = 0;
        regionSizes[ARMJIT_Memory::memregion_NewSharedWRAM_B] = 0;
        regionSizes[ARMJIT_Memory::memregion_NewSharedWRAM_C] = 0;
    }

    size_t entries = 0;
    for (u32 size : regionSizes)
        entries += size / 2;
    FastBlockLookupMemory.reset(new u64[entries]);
    std::fill_n(FastBlockLookupMemory.get(), entries, UINT64_MAX);

    u64* table = FastBlockLookupMemory.get();
    for (int i = 0; i < ARMJIT_Memory::memregions_Count; i++)
    {
        if (regionSizes[i])
        {
            FastBlockLookupRegions[i] = table;
            table += regionSizes[i] / 2;
        }
    }
}

// All lookup table writes go through here: ResetBlockCache clears only the entries listed.
void ARMJIT::SetLookupEntry(u32 localAddr, u64 value) noexcept
{
    u64* entry = &FastBlockLookupRegions[localAddr >> 27][(localAddr & 0x7FFFFFF) / 2];
    if (*entry == UINT64_MAX)
        UsedLookupEntries.push_back(localAddr);
    *entry = value;
}

void ARMJIT::RetireJitBlock(JitBlock* block) noexcept
{
    auto it = RestoreCandidates.find(block->InstrHash);
    if (it != RestoreCandidates.end())
    {
        delete it->second;
        it->second = block;
    }
    else
    {
        RestoreCandidates[block->InstrHash] = block;
    }
}

void ARMJIT::SetJITArgs(JITArgs args) noexcept
{
    args.FastMemory = args.FastMemory && ARMJIT_Memory::IsFastMemSupported();
    args.MaxBlockSize = std::clamp(args.MaxBlockSize, 1u, 32u);

    if (MaxBlockSize != args.MaxBlockSize
        || LiteralOptimizations != args.LiteralOptimizations
        || BranchOptimizations != args.BranchOptimizations
        || FastMemory != args.FastMemory)
        ResetBlockCache();

    MaxBlockSize = args.MaxBlockSize;
    LiteralOptimizations = args.LiteralOptimizations;
    BranchOptimizations = args.BranchOptimizations;
    FastMemory = args.FastMemory;
}

void ARMJIT::SetMaxBlockSize(int size) noexcept
{
    SetJITArgs(JITArgs{static_cast<unsigned>(size), LiteralOptimizations, BranchOptimizations, FastMemory});
}

void ARMJIT::SetLiteralOptimizations(bool enabled) noexcept
{
    SetJITArgs(JITArgs{static_cast<unsigned>(MaxBlockSize), enabled, BranchOptimizations, FastMemory});
}

void ARMJIT::SetBranchOptimizations(bool enabled) noexcept
{
    SetJITArgs(JITArgs{static_cast<unsigned>(MaxBlockSize), LiteralOptimizations, enabled, FastMemory});
}

void ARMJIT::SetFastMemory(bool enabled) noexcept
{
    SetJITArgs(JITArgs{static_cast<unsigned>(MaxBlockSize), LiteralOptimizations, BranchOptimizations, enabled});
}

void ARMJIT::SetFastBlockLoads(bool enabled) noexcept
{
    if (FastBlockLoads == enabled)
        return;
    FastBlockLoads = enabled;
    // nothing to throw away before the first block (the app sets it right after creating the NDS)
    if (!JitBlocks9.empty() || !JitBlocks7.empty())
        ResetBlockCache();
}

void ARMJIT::SetJitDispatch(bool enabled) noexcept
{
    if (JitDispatch == enabled)
        return;
    JitDispatch = enabled;
    // as SetFastBlockLoads: the app sets it right after creating the NDS, before anything compiles
    if (!JitBlocks9.empty() || !JitBlocks7.empty())
        ResetBlockCache();
}

void ARMJIT::SetLdmStats(bool enabled) noexcept
{
    LdmStats::SetEnabled(enabled);
}

bool ARMJIT::LdmStatsEnabled() const noexcept
{
    return LdmStats::Enabled;
}

// Reads past CodeRead32, which would change CodeCycles and uses the region of the current PC.
static bool CodeWordChanged(ARM* cpu, u32 addr, u32 value, bool thumb)
{
    // the ARM7 BIOS can't change, and it reads as ones once the PC has left it
    if (cpu->Num == 1 && addr < 0x02000000)
        return false;
    // for the second halfword of a word both rotate it into the low half
    u32 word = cpu->Num == 0 ? SlowRead9<u32, 0>(addr, (ARMv5*)cpu) : SlowRead7<u32, 0>(addr);
    return (word ^ value) & (thumb ? 0xFFFF : 0xFFFFFFFF);
}

void ARMJIT::CompileBlock(ARM* cpu) noexcept
{
    bool thumb = cpu->CPSR & 0x20;

    u32 blockAddr = cpu->R[15] - (thumb ? 2 : 4);

    u32 localAddr = LocaliseCodeAddress(cpu->Num, blockAddr);
    if (!localAddr)
    {
        Log(LogLevel::Warn, "trying to compile non executable code? %x\n", blockAddr);
    }

    auto& map = cpu->Num == 0 ? JitBlocks9 : JitBlocks7;
    auto existingBlockIt = map.find(blockAddr);
    if (existingBlockIt != map.end())
    {
        // there's already a block, though it's not inside the fast map
        // could be that there are two blocks at the same physical addr
        // but different mirrors
        u32 otherLocalAddr = existingBlockIt->second->StartAddrLocal;

        if (localAddr == otherLocalAddr)
        {
            JIT_DEBUGPRINT("switching out block %x %x %x\n", localAddr, blockAddr, existingBlockIt->second->StartAddr);

            SetLookupEntry(localAddr, (((u64)blockAddr | cpu->Num) << 32)
                | JITCompiler.SubEntryOffset(existingBlockIt->second->EntryPoint));
            return;
        }

        // some memory has been remapped; the old block must leave its range lists and lookup entry too, as after a write to it
        InvalidateByAddr(otherLocalAddr);
    }

    FetchedInstr instrs[MaxBlockSize];
    int i = 0;
    u32 r15 = cpu->R[15];

    u32 addressRanges[MaxBlockSize];
    u32 addressMasks[MaxBlockSize];
    memset(addressMasks, 0, MaxBlockSize * sizeof(u32));
    u32 numAddressRanges = 0;

    u32 numLiterals = 0;
    u32 literalLoadAddrs[MaxBlockSize];
    u32 literalAddrs[MaxBlockSize];
    // they are going to be hashed
    u32 literalValues[MaxBlockSize];
    u32 instrValues[MaxBlockSize];
    u32 instrAddrs[MaxBlockSize];
    // due to instruction merging i might not reflect the amount of actual instructions
    u32 numInstrs = 0;

    u32 writeAddrs[MaxBlockSize];
    u32 numWriteAddrs = 0, writeAddrsTranslated = 0;

    cpu->FillPipeline();
    u32 nextInstr[2] = {cpu->NextInstr[0], cpu->NextInstr[1]};
    u32 nextInstrAddr[2] = {blockAddr, r15};

    JIT_DEBUGPRINT("start block %x %08x (%x)\n", blockAddr, cpu->CPSR, localAddr);

    u32 lastSegmentStart = blockAddr;
    u32 lr;
    bool hasLink = false;

    bool hasMemoryInstr = false;

    do
    {
        r15 += thumb ? 2 : 4;

        instrs[i].BranchFlags = 0;
        instrs[i].SetFlags = 0;
        instrs[i].Instr = nextInstr[0];
        nextInstr[0] = nextInstr[1];

        instrs[i].Addr = nextInstrAddr[0];
        nextInstrAddr[0] = nextInstrAddr[1];
        nextInstrAddr[1] = r15;
        JIT_DEBUGPRINT("instr %08x %x\n", instrs[i].Instr & (thumb ? 0xFFFF : ~0), instrs[i].Addr);

        instrAddrs[numInstrs] = instrs[i].Addr;
        instrValues[numInstrs++] = instrs[i].Instr;

        u32 translatedAddr = LocaliseCodeAddress(cpu->Num, instrs[i].Addr);
        assert(translatedAddr >> 27);
        u32 translatedAddrRounded = translatedAddr & ~0x1FF;
        if (i == 0 || translatedAddrRounded != addressRanges[numAddressRanges - 1])
        {
            bool returning = false;
            for (u32 j = 0; j < numAddressRanges; j++)
            {
                if (addressRanges[j] == translatedAddrRounded)
                {
                    std::swap(addressRanges[j], addressRanges[numAddressRanges - 1]);
                    std::swap(addressMasks[j], addressMasks[numAddressRanges - 1]);
                    returning = true;
                    break;
                }
            }
            if (!returning)
                addressRanges[numAddressRanges++] = translatedAddrRounded;
        }
        addressMasks[numAddressRanges - 1] |= 1 << ((translatedAddr & 0x1FF) / 16);

        if (cpu->Num == 0)
        {
            ARMv5* cpuv5 = (ARMv5*)cpu;
            if (thumb && r15 & 0x2)
            {
                nextInstr[1] >>= 16;
                instrs[i].CodeCycles = 0;
            }
            else
            {
                nextInstr[1] = cpuv5->CodeRead32(r15, false);
                instrs[i].CodeCycles = cpu->CodeCycles;
            }
        }
        else
        {
            ARMv4* cpuv4 = (ARMv4*)cpu;
            if (thumb)
                nextInstr[1] = cpuv4->CodeRead16(r15);
            else
                nextInstr[1] = cpuv4->CodeRead32(r15);
            instrs[i].CodeCycles = cpu->CodeCycles;
        }
        instrs[i].Info = ARMInstrInfo::Decode(thumb, cpu->Num, instrs[i].Instr, LiteralOptimizations);

        hasMemoryInstr |= thumb
            ? (instrs[i].Info.Kind >= ARMInstrInfo::tk_LDR_PCREL && instrs[i].Info.Kind <= ARMInstrInfo::tk_STMIA)
            : (instrs[i].Info.Kind >= ARMInstrInfo::ak_STR_REG_LSL && instrs[i].Info.Kind <= ARMInstrInfo::ak_STM);

        cpu->R[15] = r15;
        cpu->CurInstr = instrs[i].Instr;
        cpu->CodeCycles = instrs[i].CodeCycles;

        if (instrs[i].Info.DstRegs & (1 << 14)
            || (!thumb
                && (instrs[i].Info.Kind == ARMInstrInfo::ak_MSR_IMM || instrs[i].Info.Kind == ARMInstrInfo::ak_MSR_REG)
                && instrs[i].Instr & (1 << 16)))
            hasLink = false;

        if (thumb)
        {
            InterpretTHUMB[instrs[i].Info.Kind](cpu);
        }
        else
        {
            if (cpu->Num == 0 && instrs[i].Info.Kind == ARMInstrInfo::ak_BLX_IMM)
            {
                ARMInterpreter::A_BLX_IMM(cpu);
            }
            else
            {
                u32 icode = ((instrs[i].Instr >> 4) & 0xF) | ((instrs[i].Instr >> 16) & 0xFF0);
                assert(InterpretARM[instrs[i].Info.Kind] == ARMInterpreter::ARMInstrTable[icode]
                    || instrs[i].Info.Kind == ARMInstrInfo::ak_MOV_REG_LSL_IMM
                    || instrs[i].Info.Kind == ARMInstrInfo::ak_Nop
                    || instrs[i].Info.Kind == ARMInstrInfo::ak_UNK);
                if (cpu->CheckCondition(instrs[i].Cond()))
                    InterpretARM[instrs[i].Info.Kind](cpu);
                else
                    cpu->AddCycles_C();
            }
        }

        instrs[i].DataCycles = cpu->DataCycles;
        instrs[i].DataRegion = cpu->DataRegion;

        u32 literalAddr;
        if (LiteralOptimizations
            && instrs[i].Info.SpecialKind == ARMInstrInfo::special_LoadLiteral
            && DecodeLiteral(thumb, instrs[i], literalAddr))
        {
            u32 translatedAddr = LocaliseCodeAddress(cpu->Num, literalAddr);
            if (!translatedAddr)
            {
                Log(LogLevel::Warn,"literal in non executable memory?\n");
            }
            if (translatedAddr && InvalidLiterals.Find(translatedAddr) == -1)
            {
                u32 translatedAddrRounded = translatedAddr & ~0x1FF;

                u32 j = 0;
                for (; j < numAddressRanges; j++)
                    if (addressRanges[j] == translatedAddrRounded)
                        break;
                if (j == numAddressRanges)
                    addressRanges[numAddressRanges++] = translatedAddrRounded;
                addressMasks[j] |= 1 << ((translatedAddr & 0x1FF) / 16);
                JIT_DEBUGPRINT("literal loading %08x %08x %08x %08x\n", literalAddr, translatedAddr, addressMasks[j], addressRanges[j]);
                cpu->DataRead32(literalAddr, &literalValues[numLiterals]);
                literalAddrs[numLiterals] = literalAddr & ~3;
                literalLoadAddrs[numLiterals++] = translatedAddr;
            }
        }
        else if (instrs[i].Info.SpecialKind == ARMInstrInfo::special_WriteMem)
            writeAddrs[numWriteAddrs++] = instrs[i].DataRegion;
        else if (thumb && instrs[i].Info.Kind == ARMInstrInfo::tk_BL_LONG_2 && i > 0
            && instrs[i - 1].Info.Kind == ARMInstrInfo::tk_BL_LONG_1)
        {
            i--;
            instrs[i].Info.Kind = ARMInstrInfo::tk_BL_LONG;
            instrs[i].Instr = (instrs[i].Instr & 0xFFFF) | (instrs[i + 1].Instr << 16);
            instrs[i].Info.DstRegs = 0xC000;
            instrs[i].Info.SrcRegs = 0;
            instrs[i].Info.EndBlock = true;
            JIT_DEBUGPRINT("merged BL\n");
        }

        if (instrs[i].Info.Branches() && BranchOptimizations
            && instrs[i].Info.Kind != (thumb ? ARMInstrInfo::tk_SVC : ARMInstrInfo::ak_SVC))
        {
            bool hasBranched = cpu->R[15] != r15;

            bool link;
            u32 cond, target, linkAddr;
            bool staticBranch = DecodeBranch(thumb, instrs[i], cond, hasLink, lr, link, linkAddr, target);
            JIT_DEBUGPRINT("branch cond %x target %x (%d)\n", cond, target, hasBranched);

            if (staticBranch)
            {
                instrs[i].BranchFlags |= branch_StaticTarget;

                bool isBackJump = false;
                if (hasBranched)
                {
                    for (int j = 0; j < i; j++)
                    {
                        if (instrs[j].Addr == target)
                        {
                            isBackJump = true;
                            break;
                        }
                    }
                }

                if (cond < 0xE && target < instrs[i].Addr && target >= lastSegmentStart)
                {
                    // we might have an idle loop
                    u32 backwardsOffset = (instrs[i].Addr - target) / (thumb ? 2 : 4);
                    if (IsIdleLoop(thumb, &instrs[i - backwardsOffset], backwardsOffset + 1))
                    {
                        instrs[i].BranchFlags |= branch_IdleBranch;
                        JIT_DEBUGPRINT("found %s idle loop %d in block %08x\n", thumb ? "thumb" : "arm", cpu->Num, blockAddr);
                    }
                }
                else if (hasBranched && !isBackJump && i + 1 < MaxBlockSize)
                {
                    if (link)
                    {
                        lr = linkAddr;
                        hasLink = true;
                    }

                    r15 = target + (thumb ? 2 : 4);
                    assert(r15 == cpu->R[15]);

                    JIT_DEBUGPRINT("block lengthened by static branch (target %x)\n", target);

                    nextInstr[0] = cpu->NextInstr[0];
                    nextInstr[1] = cpu->NextInstr[1];

                    nextInstrAddr[0] = target;
                    nextInstrAddr[1] = r15;

                    lastSegmentStart = target;

                    instrs[i].Info.EndBlock = false;

                    if (cond < 0xE)
                        instrs[i].BranchFlags |= branch_FollowCondTaken;
                }
            }

            if (!hasBranched && cond < 0xE && i + 1 < MaxBlockSize)
            {
                JIT_DEBUGPRINT("block lengthened by untaken branch\n");
                instrs[i].Info.EndBlock = false;
                instrs[i].BranchFlags |= branch_FollowCondNotTaken;
            }
        }

        i++;

        bool canCompile = JITCompiler.CanCompile(thumb, instrs[i - 1].Info.Kind);
        bool secondaryFlagReadCond = !canCompile || (instrs[i - 1].BranchFlags & (branch_FollowCondTaken | branch_FollowCondNotTaken));
        if (instrs[i - 1].Info.ReadFlags != 0 || secondaryFlagReadCond)
            FloodFillSetFlags(instrs, i - 2, !secondaryFlagReadCond ? instrs[i - 1].Info.ReadFlags : 0xF);
    } while(!instrs[i - 1].Info.EndBlock && i < MaxBlockSize && !cpu->Halted && (!cpu->IRQ || (cpu->CPSR & 0x80)));

    // the block isn't in the range lists yet, so nothing else notices its own writes to its code and literals
    bool stale = false;
    for (u32 j = 0; j < numInstrs && !stale; j++)
        stale = CodeWordChanged(cpu, instrAddrs[j], instrValues[j], thumb);

    for (u32 k = 0; k < numLiterals; k++)
    {
        bool written = CodeWordChanged(cpu, literalAddrs[k], literalValues[k], false);
        // a write before the load doesn't show in the value, but the next run may write another one
        for (u32 j = 0; j < numWriteAddrs && !written; j++)
            written = LocaliseCodeAddress(cpu->Num, writeAddrs[j]) == literalLoadAddrs[k];
        if (written)
        {
            if (InvalidLiterals.Find(literalLoadAddrs[k]) == -1)
                InvalidLiterals.Add(literalLoadAddrs[k]);
            stale = true;
        }
    }

    // it has already run once here, so the caller moves on and the next start reads the new words
    if (stale)
        return;

    u32 literalHash = (u32)XXH3_64bits(literalValues, numLiterals * 4);
    u32 instrHash = (u32)XXH3_64bits(instrValues, numInstrs * 4);

    auto prevBlockIt = RestoreCandidates.find(instrHash);
    JitBlock* prevBlock = NULL;
    bool mayRestore = true;
    if (prevBlockIt != RestoreCandidates.end())
    {
        prevBlock = prevBlockIt->second;
        RestoreCandidates.erase(prevBlockIt);

        mayRestore = prevBlock->Num == cpu->Num && prevBlock->StartAddr == blockAddr && prevBlock->LiteralHash == literalHash;

        if (mayRestore && prevBlock->NumAddresses == numAddressRanges)
        {
            for (u32 j = 0; j < numAddressRanges; j++)
            {
                if (prevBlock->AddressRanges()[j] != addressRanges[j]
                    || prevBlock->AddressMasks()[j] != addressMasks[j])
                {
                    mayRestore = false;
                    break;
                }
            }
        }
        else
            mayRestore = false;
    }
    else
    {
        mayRestore = false;
    }

    JitBlock* block;
    if (!mayRestore)
    {
        if (prevBlock)
            delete prevBlock;

        block = new JitBlock(cpu->Num, i, numAddressRanges, numLiterals);
        block->LiteralHash = literalHash;
        block->InstrHash = instrHash;
        for (u32 j = 0; j < numAddressRanges; j++)
            block->AddressRanges()[j] = addressRanges[j];
        for (u32 j = 0; j < numAddressRanges; j++)
            block->AddressMasks()[j] = addressMasks[j];
        for (int j = 0; j < numLiterals; j++)
            block->Literals()[j] = literalLoadAddrs[j];

        block->StartAddr = blockAddr;
        block->StartAddrLocal = localAddr;

        FloodFillSetFlags(instrs, i - 1, 0xF);

        JitEnableWrite();
        block->EntryPoint = JITCompiler.CompileBlock(cpu, thumb, instrs, i, hasMemoryInstr);
        JitEnableExecute();

        JIT_DEBUGPRINT("block start %p\n", block->EntryPoint);
    }
    else
    {
        JIT_DEBUGPRINT("restored! %p\n", prevBlock);
        block = prevBlock;
    }

    assert((localAddr & 1) == 0);
    for (u32 j = 0; j < numAddressRanges; j++)
    {
        assert(addressRanges[j] == block->AddressRanges()[j]);
        assert(addressMasks[j] == block->AddressMasks()[j]);
        assert(addressMasks[j] != 0);

        AddressRange* region = CodeMemRegions[addressRanges[j] >> 27];

        if (!PageContainsCode(&region[(addressRanges[j] & 0x7FFF000 & ~(Memory.PageSize - 1)) / 512], Memory.PageSize))
            Memory.SetCodeProtection(addressRanges[j] >> 27, addressRanges[j] & 0x7FFFFFF, true);

        AddressRange* range = &region[(addressRanges[j] & 0x7FFFFFF) / 512];
        range->Code |= addressMasks[j];
        range->Blocks.Add(block);
    }

    if (cpu->Num == 0)
        JitBlocks9[blockAddr] = block;
    else
        JitBlocks7[blockAddr] = block;

    SetLookupEntry(localAddr, (((u64)blockAddr | cpu->Num) << 32) | JITCompiler.SubEntryOffset(block->EntryPoint));
}

void ARMJIT::InvalidateByAddr(u32 localAddr) noexcept
{
    JIT_DEBUGPRINT("invalidating by addr %x\n", localAddr);

    AddressRange* region = CodeMemRegions[localAddr >> 27];
    AddressRange* range = &region[(localAddr & 0x7FFFFFF) / 512];
    u32 mask = 1 << ((localAddr & 0x1FF) / 16);

    range->Code = 0;
    for (int i = 0; i < range->Blocks.Length;)
    {
        JitBlock* block = range->Blocks[i];

        bool invalidated = false;
        u32 blockMask = 0;
        for (int j = 0; j < block->NumAddresses; j++)
        {
            if (block->AddressRanges()[j] == (localAddr & ~0x1FF))
            {
                blockMask = block->AddressMasks()[j];
                invalidated = blockMask & mask;
                break;
            }
        }
        assert(blockMask);
        if (!invalidated)
        {
            range->Code |= blockMask;
            i++;
            continue;
        }
        range->Blocks.Remove(i);

        if (range->Blocks.Length == 0
            && !PageContainsCode(&region[(localAddr & 0x7FFF000 & ~(Memory.PageSize - 1)) / 512], Memory.PageSize))
        {
            Memory.SetCodeProtection(localAddr >> 27, localAddr & 0x7FFFFFF, false);
        }

        bool literalInvalidation = false;
        for (int j = 0; j < block->NumLiterals; j++)
        {
            u32 addr = block->Literals()[j];
            if (addr == localAddr)
            {
                if (InvalidLiterals.Find(localAddr) == -1)
                {
                    InvalidLiterals.Add(localAddr);
                    JIT_DEBUGPRINT("found invalid literal %d\n", InvalidLiterals.Length);
                }
                literalInvalidation = true;
                break;
            }
        }
        for (int j = 0; j < block->NumAddresses; j++)
        {
            u32 addr = block->AddressRanges()[j];
            if ((addr / 512) != (localAddr / 512))
            {
                AddressRange* otherRegion = CodeMemRegions[addr >> 27];
                AddressRange* otherRange = &otherRegion[(addr & 0x7FFFFFF) / 512];
                assert(otherRange != range);

                bool removed = otherRange->Blocks.RemoveByValue(block);
                assert(removed);

                if (otherRange->Blocks.Length == 0)
                {
                    if (!PageContainsCode(&otherRegion[(addr & 0x7FFF000 & ~(Memory.PageSize - 1)) / 512], Memory.PageSize))
                        Memory.SetCodeProtection(addr >> 27, addr & 0x7FFFFFF, false);

                    otherRange->Code = 0;
                }
            }
        }

        SetLookupEntry(block->StartAddrLocal, (u64)UINT32_MAX << 32);
        if (block->Num == 0)
            JitBlocks9.erase(block->StartAddr);
        else
            JitBlocks7.erase(block->StartAddr);

        if (!literalInvalidation)
        {
            RetireJitBlock(block);
        }
        else
        {
            delete block;
        }
    }
}

void ARMJIT::CheckAndInvalidateITCM() noexcept
{
    for (u32 i = 0; i < ITCMPhysicalSize; i+=512)
    {
        if (CodeIndexITCM[i / 512].Code)
        {
            // maybe using bitscan would be better here?
            // The thing is that in densely populated sets
            // The old fashioned way can actually be faster
            for (u32 j = 0; j < 512; j += 16)
            {
                if (CodeIndexITCM[i / 512].Code & (1 << ((j & 0x1FF) / 16)))
                    InvalidateByAddr((i+j) | (ARMJIT_Memory::memregion_ITCM << 27));
            }
        }
    }
}

void ARMJIT::CheckAndInvalidateWVRAM(int bank) noexcept
{
    u32 start = bank == 1 ? 0x20000 : 0;
    for (u32 i = start; i < start+0x20000; i+=512)
    {
        if (CodeIndexARM7WVRAM[i / 512].Code)
        {
            for (u32 j = 0; j < 512; j += 16)
            {
                if (CodeIndexARM7WVRAM[i / 512].Code & (1 << ((j & 0x1FF) / 16)))
                    InvalidateByAddr((i+j) | (ARMJIT_Memory::memregion_VWRAM << 27));
            }
        }
    }
}

JitBlockEntry ARMJIT::LookUpBlock(u32 num, u64* entries, u32 offset, u32 addr) noexcept
{
    u64* entry = &entries[offset / 2];
    if (*entry >> 32 == (addr | num))
        return JITCompiler.AddEntryOffset((u32)*entry);
    return NULL;
}

bool ARMJIT::SetupExecutableRegion(u32 num, u32 blockAddr, u64*& entry, u32& start, u32& size) noexcept
{
    // amazingly ignoring the DTCM is the proper behaviour for code fetches
    int region = num == 0
        ? Memory.ClassifyAddress9(blockAddr)
        : Memory.ClassifyAddress7(blockAddr);

    u32 memoryOffset;
    if (FastBlockLookupRegions[region]
        && Memory.GetMirrorLocation(region, num, blockAddr, memoryOffset, start, size))
    {
        //printf("setup exec region %d %d %08x %08x %x %x\n", num, region, blockAddr, start, size, memoryOffset);
        entry = FastBlockLookupRegions[region] + memoryOffset / 2;
        return true;
    }
    return false;
}

template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_MainRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_MainRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_SharedWRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_SharedWRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_WRAM7>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_VWRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_VRAM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_ITCM>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_NewSharedWRAM_A>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_NewSharedWRAM_A>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_NewSharedWRAM_B>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_NewSharedWRAM_B>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<0, ARMJIT_Memory::memregion_NewSharedWRAM_C>(u32) noexcept;
template void ARMJIT::CheckAndInvalidate<1, ARMJIT_Memory::memregion_NewSharedWRAM_C>(u32) noexcept;

void ARMJIT::ResetBlockCache() noexcept
{
    Log(LogLevel::Debug, "Resetting JIT block cache...\n");

    // could be replace through a function which only resets
    // the permissions but we're too lazy
    Memory.Reset();

    InvalidLiterals.Clear();
    for (u32 localAddr : UsedLookupEntries)
        FastBlockLookupRegions[localAddr >> 27][(localAddr & 0x7FFFFFF) / 2] = UINT64_MAX;
    UsedLookupEntries.clear();
    for (auto it = RestoreCandidates.begin(); it != RestoreCandidates.end(); it++)
        delete it->second;
    RestoreCandidates.clear();
    for (auto it : JitBlocks9)
    {
        JitBlock* block = it.second;
        for (int j = 0; j < block->NumAddresses; j++)
        {
            u32 addr = block->AddressRanges()[j];
            AddressRange* range = &CodeMemRegions[addr >> 27][(addr & 0x7FFFFFF) / 512];
            range->Blocks.Clear();
            range->Code = 0;
        }
        delete block;
    }
    for (auto it : JitBlocks7)
    {
        JitBlock* block = it.second;
        for (int j = 0; j < block->NumAddresses; j++)
        {
            u32 addr = block->AddressRanges()[j];
            AddressRange* range = &CodeMemRegions[addr >> 27][(addr & 0x7FFFFFF) / 512];
            range->Blocks.Clear();
            range->Code = 0;
        }
        delete block;
    }
    JitBlocks9.clear();
    JitBlocks7.clear();

    JITCompiler.Reset();
}

void ARMJIT::JitEnableWrite() noexcept
{
    #if defined(__APPLE__) && defined(__aarch64__)
        if (__builtin_available(macOS 11.0, *))
            pthread_jit_write_protect_np(false);
    #elif defined(__NetBSD__)
        mprotect(JITCompiler.CodeMemBase, ARMJIT_Global::CodeMemorySliceSize, PROT_READ | PROT_WRITE);
    #endif
}

void ARMJIT::JitEnableExecute() noexcept
{
    #if defined(__APPLE__) && defined(__aarch64__)
        if (__builtin_available(macOS 11.0, *))
            pthread_jit_write_protect_np(true);
    #elif defined(__NetBSD__)
        mprotect(JITCompiler.CodeMemBase, ARMJIT_Global::CodeMemorySliceSize, PROT_READ | PROT_EXEC);
    #endif
}

}
