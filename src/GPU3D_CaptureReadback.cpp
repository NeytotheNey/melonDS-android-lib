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

#include "GPU3D_CaptureReadback.h"

#include <chrono>
#include <cstring>
#include <thread>

#include <GLES2/gl2ext.h>

#include "GPU3D_CaptureHardwareBuffer.h"
#include "Platform.h"

namespace melonDS
{

void CaptureReadback::Create() noexcept
{
    glGenBuffers(1, &Line0.ID);
    glGenBuffers(1, &Early.ID);
}

void CaptureReadback::Delete() noexcept
{
    for (Buffer* buffer : { &Line0, &Early })
    {
        glDeleteBuffers(1, &buffer->ID);
        DropFence(*buffer);
        if (buffer->Hardware)
        {
            // GL leaves its lifetime to us, so the GPU may not still write to it
            glFinish();
            CaptureHardwareBuffer::Release(buffer->Hardware);
        }
        *buffer = {};
    }
}

void CaptureReadback::Allocate() noexcept
{
    if (Line0.Hardware)
        return;
    for (const Buffer* buffer : { &Line0, &Early })
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer->ID);
        glBufferData(GL_PIXEL_PACK_BUFFER, Size, nullptr, GL_DYNAMIC_READ);
    }
}

void CaptureReadback::PickBuffers(int wanted) noexcept
{
    if (Picked)
        return;
    Picked = true;
    if (wanted == 0 || (wanted < 0 && !CaptureHardwareBuffer::IsFaster()))
        return;

    // new names, as Compute's buffers have storage by now
    Delete();
    Create();
    if (!AttachHardware())
        Allocate();
}

bool CaptureReadback::AttachHardware() noexcept
{
    for (Buffer* buffer : { &Line0, &Early })
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer->ID);
        buffer->Hardware = CaptureHardwareBuffer::Attach(Size);
        if (!buffer->Hardware)
        {
            Delete();
            Create();
            return false;
        }
    }
    return true;
}

void CaptureReadback::DropFence(Buffer& buffer) noexcept
{
    if (buffer.Fence)
    {
        glDeleteSync(buffer.Fence);
        buffer.Fence = nullptr;
    }
}

void CaptureReadback::NoteReadback(Buffer& buffer, bool wantFence) noexcept
{
    DropFence(buffer);
    // what EXT_buffer_storage asks for before a fence, for the CPU to see GPU writes outside of a map call
    if (buffer.Hardware)
        glMemoryBarrier(GL_CLIENT_MAPPED_BUFFER_BARRIER_BIT_EXT);
    if (wantFence || buffer.Hardware)
        buffer.Fence = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    // Read takes no fence as finished
    if (buffer.Hardware && !buffer.Fence)
        glFinish();
}

void CaptureReadback::Wait(Buffer& buffer, int spinUs) noexcept
{
    WaitNs = 0;
    if (!buffer.Fence)
        return;

    using Clock = std::chrono::steady_clock;
    const Clock::time_point start = Clock::now();
    const Clock::time_point deadline = start + std::chrono::microseconds(spinUs);
    GLbitfield flags = GL_SYNC_FLUSH_COMMANDS_BIT;
    GLenum result;
    while ((result = glClientWaitSync(buffer.Fence, flags, 0)) == GL_TIMEOUT_EXPIRED && Clock::now() < deadline)
    {
        flags = 0;
        std::this_thread::yield();
    }
    // the map call waits for what is left, but a lock doesn't
    if (buffer.Hardware && result == GL_TIMEOUT_EXPIRED)
        result = glClientWaitSync(buffer.Fence, GL_SYNC_FLUSH_COMMANDS_BIT, 1000000000);
    if (buffer.Hardware && result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED)
        glFinish();
    DropFence(buffer);
    WaitNs = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
}

void CaptureReadback::Read(Buffer& buffer, void* dst, int spinUs) noexcept
{
    CAPREAD_BEGIN();
    Wait(buffer, spinUs);
    CAPREAD_LAP(Poll);

    const void* locked = nullptr;
    if (buffer.Hardware && !LockFailed)
    {
        locked = CaptureHardwareBuffer::Lock(buffer.Hardware);
        LockFailed = !locked;
        if (LockFailed)
            Platform::Log(Platform::LogLevel::Warn, "Capture readback: the hardware buffer didn't lock, GL maps it from now on\n");
    }
    const void* data = locked;
    if (!locked)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer.ID);
        data = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, Size, GL_MAP_READ_BIT);
    }
    CAPREAD_LAP(Map);

    // without data the last picture stays
    if (data)
        memcpy(dst, data, Size);
    CAPREAD_LAP(Copy);

    if (locked)
        CaptureHardwareBuffer::Unlock(buffer.Hardware);
    else
        glUnmapBuffer(GL_PIXEL_PACK_BUFFER);
    CAPREAD_LAP(Unmap);
}

}
