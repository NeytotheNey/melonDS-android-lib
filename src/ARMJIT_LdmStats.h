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

#ifndef ARMJIT_LDMSTATS_H
#define ARMJIT_LDMSTATS_H

#ifdef JIT_ENABLED

#include "types.h"

namespace melonDS::LdmStats
{

extern bool Enabled;

enum
{
    Compile_Fast,
    Compile_FastCond,
    Compile_FastThumb,
    Compile_Single,
    Compile_NoFastmem,
    Compile_LdmFast,
    Compile_UserMode,
    Compile_Region,
    Compile_Count
};

void SetEnabled(bool enabled) noexcept;
// SlowBlockTransfer9/7, returnAddress is the JIT code that called it
void NoteTransfer(u32 num, bool write, u32 addr, u32 words, const void* returnAddress) noexcept;
// Comp_MemAccessBlock; predictedAddr is the address the block's first run touched (FetchedInstr::DataRegion)
void NoteCompile(u32 num, bool store, int outcome, u32 predictedAddr) noexcept;
// RewriteMemAccess: block is num * 2 + store for a block transfer's fast path, -1 for a single load or store
void NotePatch(int block) noexcept;
// NDS::RunFrame, once a frame
void EndFrame() noexcept;

}

#endif

#endif
