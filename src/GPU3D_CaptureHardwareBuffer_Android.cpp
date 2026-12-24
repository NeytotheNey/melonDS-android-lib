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

#include "GPU3D_CaptureHardwareBuffer.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2ext.h>
#include <android/hardware_buffer.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <memory>

#include "GPU3D_CaptureReadback.h"
#include "Platform.h"
#include "types.h"

namespace melonDS::CaptureHardwareBuffer
{

static bool HasExternalBuffer() noexcept
{
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++)
    {
        const char* name = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        if (name && strcmp(name, "GL_EXT_external_buffer") == 0)
            return true;
    }
    return false;
}

static void* Refused(const char* what, int error, AHardwareBuffer* buffer) noexcept
{
    Platform::Log(Platform::LogLevel::Warn, "Capture readback: no hardware buffer, %s failed (0x%x)\n", what, error);
    if (buffer)
        AHardwareBuffer_release(buffer);
    return nullptr;
}

void* Attach(GLsizeiptr size) noexcept
{
    auto clientBufferOf = (PFNEGLGETNATIVECLIENTBUFFERANDROIDPROC)eglGetProcAddress("eglGetNativeClientBufferANDROID");
    auto bufferStorageExternal = (PFNGLBUFFERSTORAGEEXTERNALEXTPROC)eglGetProcAddress("glBufferStorageExternalEXT");
    if (!HasExternalBuffer() || !clientBufferOf || !bufferStorageExternal)
        return Refused("GL_EXT_external_buffer", 0, nullptr);

    AHardwareBuffer_Desc desc {};
    desc.width = (u32)size;
    desc.height = 1;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_BLOB;
    desc.usage = AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER;
    AHardwareBuffer* buffer = nullptr;
    if (const int error = AHardwareBuffer_allocate(&desc, &buffer))
        return Refused("AHardwareBuffer_allocate", error, nullptr);
    if (!Lock(buffer))
        return Refused("AHardwareBuffer_lock", 0, buffer);
    Unlock(buffer);

    EGLClientBuffer client = clientBufferOf(buffer);
    if (!client)
        return Refused("eglGetNativeClientBufferANDROID", eglGetError(), buffer);
    // older errors aren't this call's; bounded, as a lost context reports one forever
    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}
    // GL maps it only after a failed lock; the persistent bit goes with the barrier in CaptureReadback::NoteReadback
    bufferStorageExternal(GL_PIXEL_PACK_BUFFER, 0, size, client, GL_MAP_READ_BIT | GL_MAP_PERSISTENT_BIT_EXT);
    if (const GLenum error = glGetError())
        return Refused("glBufferStorageExternalEXT", (int)error, buffer);
    return buffer;
}

void Release(void* hardware) noexcept
{
    AHardwareBuffer_release((AHardwareBuffer*)hardware);
}

const void* Lock(void* hardware) noexcept
{
    void* data = nullptr;
    const int error = AHardwareBuffer_lock((AHardwareBuffer*)hardware, AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN, -1, nullptr, &data);
    return error == 0 ? data : nullptr;
}

void Unlock(void* hardware) noexcept
{
    // nothing was written, so a failure loses nothing
    (void)AHardwareBuffer_unlock((AHardwareBuffer*)hardware, nullptr);
}

// The shortest read of each kind of buffer, after readbacks like the renderers'; returns why the hardware buffer can't be used, or null.
static const char* TimeReads(CaptureReadback& gl, CaptureReadback& hardware, s64& glNs, s64& hardwareNs) noexcept
{
    using Clock = std::chrono::steady_clock;
    // The first check has no older picture to find, and a device that fails 60% of the other 8 passes them once in 1500 times.
    constexpr int CHECK_ROUNDS = 9;
    constexpr int GL_ROUNDS = 3;
    const auto picture = std::make_unique<u32[]>(256 * 192);

    auto timeRead = [&picture](CaptureReadback& readback)
    {
        glBindBuffer(GL_PIXEL_PACK_BUFFER, readback.Line0.ID);
        glReadPixels(0, 0, 256, 192, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        readback.NoteReadback(readback.Line0, false);
        glFinish();
        const Clock::time_point start = Clock::now();
        readback.Read(readback.Line0, picture.get(), 0);
        return (s64)std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
    };

    glNs = hardwareNs = std::numeric_limits<s64>::max();
    for (int round = 0; round < CHECK_ROUNDS; round++)
    {
        // no color twice, and all of them whole steps of 8 bits, so that nothing rounds
        const u8 level = (u8)(25 * (round + 1));
        const u8 bytes[4] = { level, (u8)(255 - level), level, 255 };
        const GLfloat color[4] = { bytes[0] / 255.f, bytes[1] / 255.f, bytes[2] / 255.f, 1.f };
        glClearBufferfv(GL_COLOR, 0, color);
        if (round < GL_ROUNDS)
            glNs = std::min(glNs, timeRead(gl));
        hardwareNs = std::min(hardwareNs, timeRead(hardware));
        if (!hardware.UsesHardware())
            return "no lock";

        // Guards against a lock that doesn't sync the CPU cache, so older pictures show through, as on the Shield TV.
        u32 expected;
        memcpy(&expected, bytes, sizeof(expected));
        if (!std::all_of(picture.get(), picture.get() + 256 * 192, [expected](u32 pixel) { return pixel == expected; }))
            return "wrong picture";
    }
    return nullptr;
}

static bool Measure() noexcept
{
    // less than this a frame isn't worth leaving the driver's own buffers
    constexpr s64 MIN_GAIN_NS = 150000;

    GLint drawFramebuffer = 0, readFramebuffer = 0, packBuffer = 0, renderbuffer = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFramebuffer);
    glGetIntegerv(GL_READ_FRAMEBUFFER_BINDING, &readFramebuffer);
    glGetIntegerv(GL_PIXEL_PACK_BUFFER_BINDING, &packBuffer);
    glGetIntegerv(GL_RENDERBUFFER_BINDING, &renderbuffer);
    // glClearBuffer goes by these two
    const GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean colorMask[4] = {};
    glGetBooleanv(GL_COLOR_WRITEMASK, colorMask);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    CaptureReadback gl, hardware;
    gl.Create();
    gl.Allocate();
    hardware.Create();
    bool faster = false;
    if (hardware.AttachHardware())
    {
        GLuint framebuffer = 0, picture = 0;
        glGenRenderbuffers(1, &picture);
        glBindRenderbuffer(GL_RENDERBUFFER, picture);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, 256, 192);
        glGenFramebuffers(1, &framebuffer);
        glBindFramebuffer(GL_FRAMEBUFFER, framebuffer);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, picture);

        s64 glNs = 0, hardwareNs = 0;
        const char* problem = "no framebuffer";
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE)
            problem = TimeReads(gl, hardware, glNs, hardwareNs);
        faster = !problem && glNs - hardwareNs >= MIN_GAIN_NS;
        Platform::Log(Platform::LogLevel::Info, "Capture readback: GL buffer %d us, hardware buffer %d us (%s), using the %s buffer\n",
            (int)(glNs / 1000), (int)(hardwareNs / 1000), problem ? problem : "right picture", faster ? "hardware" : "GL");

        glDeleteFramebuffers(1, &framebuffer);
        glDeleteRenderbuffers(1, &picture);
    }
    gl.Delete();
    hardware.Delete();

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)drawFramebuffer);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, (GLuint)readFramebuffer);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, (GLuint)packBuffer);
    glBindRenderbuffer(GL_RENDERBUFFER, (GLuint)renderbuffer);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
    glColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
    return faster;
}

bool IsFaster() noexcept
{
    static const bool faster = Measure();
    return faster;
}

}
