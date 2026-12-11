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

#ifndef OPENGLSUPPORT_H
#define OPENGLSUPPORT_H

#include <stdio.h>
#include <string.h>

#include "Platform.h"
#include "PlatformOGL.h"

namespace melonDS::OpenGL
{

// what the compute program cache did for a batch of CompileComputeProgram calls
struct ShaderCacheStats
{
    u32 Programs = 0;
    // Hits (loaded from a binary), misses (compiled), rejected (driver turned the binary down), uncached (no cache).
    u32 Hits = 0, Misses = 0, Rejected = 0, Uncached = 0;
    u64 BytesLoaded = 0, BytesSaved = 0;
};

// The file the compute program cache lives in, picked by the frontend (private storage it may lose); empty means no cache.
void SetShaderCachePath(const std::string& path);
// Writes the file again if programs were added or stamps went stale, dropping the least recently used; once per batch.
void SaveShaderCache(ShaderCacheStats& stats);
// frees the programs held in memory, which the next lookup reads from the file again
void ReleaseShaderCache();

struct AttributeTarget
{
    const char* Name;
    u32 Location;
};


// with a cache, as CompileComputeProgram
bool CompileVertexFragmentProgram(GLuint& result,
    const std::string& vs, const std::string& fs,
    const std::string& name,
    const std::initializer_list<AttributeTarget>& vertexInAttrs,
    const std::initializer_list<AttributeTarget>& fragmentOutAttrs,
    ShaderCacheStats* cache = nullptr);

// With a cache, loads a program compiled before from the same source on the same driver, and keeps a new one for next time.
bool CompileComputeProgram(GLuint& result, const std::string& source, const std::string& name, ShaderCacheStats* cache = nullptr);
// The cache's two halves for a program built elsewhere: a hit loads the binary into a new program, a miss builds nothing.
bool LoadCachedComputeProgram(GLuint& result, const std::string& source, const std::string& name, ShaderCacheStats& cache);
// Puts the binary of a program linked with GL_PROGRAM_BINARY_RETRIEVABLE_HINT from this full source into the cache.
void StoreComputeProgram(GLuint program, const std::string& source, const std::string& name, ShaderCacheStats& cache);
// Compiles and links with the binary retrievable and the driver's message in error; no global, so any thread with a context.
bool BuildRetrievableComputeProgram(GLuint& result, const std::string& source, const std::string& name, std::string& error);
// The driver's message for the last failed compile or link (compile thread only), empty if the last compute build had none.
const std::string& LastShaderError();

}

#endif // OPENGLSUPPORT_H
