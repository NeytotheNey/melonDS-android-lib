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

#ifndef GPU3D_CAPTUREHARDWAREBUFFER_H
#define GPU3D_CAPTUREHARDWAREBUFFER_H

#include "PlatformOGL.h"

// An Android hardware buffer as a pixel buffer's storage, which some drivers cache for the CPU where they don't cache their own.
namespace melonDS::CaptureHardwareBuffer
{

#ifdef __ANDROID__
// Whether reading back through one saves enough on this device, measured at the first call; the context has to be current.
[[nodiscard]] bool IsFaster() noexcept;
// New storage for the buffer bound to GL_PIXEL_PACK_BUFFER; nullptr after logging what refused.
[[nodiscard]] void* Attach(GLsizeiptr size) noexcept;
// GL holds no reference, so only once the GL buffer is deleted and the GPU is done.
void Release(void* hardware) noexcept;
// Only when the GPU has finished writing; nullptr when it fails.
[[nodiscard]] const void* Lock(void* hardware) noexcept;
void Unlock(void* hardware) noexcept;
#else
[[nodiscard]] inline bool IsFaster() noexcept { return false; }
[[nodiscard]] inline void* Attach(GLsizeiptr) noexcept { return nullptr; }
inline void Release(void*) noexcept {}
[[nodiscard]] inline const void* Lock(void*) noexcept { return nullptr; }
inline void Unlock(void*) noexcept {}
#endif

}

#endif
