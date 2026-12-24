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

#ifndef GPU3D_CAPTUREREADBACK_H
#define GPU3D_CAPTUREREADBACK_H

#ifdef OGLRENDERER_ENABLED

#include "GPU3D_CaptureReadLog.h"
#include "PlatformOGL.h"
#include "types.h"

namespace melonDS
{

// The pixel buffers display capture reads the 3D image back through, for the OpenGL and compute renderers.
class CaptureReadback
{
public:
    static constexpr GLsizeiptr Size = 256 * 192 * 4;

    struct Buffer
    {
        GLuint ID = 0;
        // for the last readback into it, gone once that is known to be finished
        GLsync Fence = nullptr;
        // the hardware buffer that is its storage (GPU3D_CaptureHardwareBuffer.h), or null for the driver's own
        void* Hardware = nullptr;
    };

    // The buffer GetLine reads and the early readback's, which the renderers swap.
    Buffer Line0, Early;
    // how long the last Read waited for the fence
    s64 WaitNs = 0;
#ifdef MELONADE_DEBUG_TOOLS
    CaptureReadLog Log;
#endif

    void Create() noexcept;
    void Delete() noexcept;
    // New storage from the driver; hardware buffers can't be resized and stay.
    void Allocate() noexcept;
    // Only the first call picks, as the renderer's first Reset has the context and a game reset comes on a thread without one.
    void PickBuffers(int wanted) noexcept;
    // For buffers without storage; when it fails, both are new ones without storage again.
    [[nodiscard]] bool AttachHardware() noexcept;
    [[nodiscard]] bool UsesHardware() const noexcept { return Line0.Hardware && !LockFailed; }

    // Right after the glReadPixels into it; a hardware buffer always gets a fence.
    void NoteReadback(Buffer& buffer, bool wantFence) noexcept;
    static void DropFence(Buffer& buffer) noexcept;
    // Waits for the readback, polling up to spinUs first so the emulator thread's clock doesn't drop in a sleep, and copies it.
    void Read(Buffer& buffer, void* dst, int spinUs) noexcept;

private:
    bool Picked = false;
    bool LockFailed = false;

    void Wait(Buffer& buffer, int spinUs) noexcept;
};

}

#endif

#endif
