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

// Color images that Vulkan draws and OpenGL samples, with the waits between the two; one version per platform (VulkanShared_*.cpp)

#ifndef VULKANSHARED_H
#define VULKANSHARED_H

#include <memory>

#include "PlatformOGL.h"
#include "VulkanDevice.h"

namespace melonDS
{

class VulkanSharing;

// One image, all calls on the GL thread; a render is BeforeSubmit, the submit and AfterSubmit, and each Blit BindForGL and EndGLUse.
class VulkanSharedImage
{
public:
    // The caller has waited for the last submit into it; the desktop waits for GL as long as WaitFence would, Android's driver keeps the memory for GL.
    ~VulkanSharedImage();
    VulkanSharedImage(const VulkanSharedImage&) = delete;
    VulkanSharedImage& operator=(const VulkanSharedImage&) = delete;

    // Records the start of a render: the image goes to COLOR_ATTACHMENT_OPTIMAL and loses its content.
    void RecordAcquire(VkCommandBuffer cmd);
    // Records the end: from COLOR_ATTACHMENT_OPTIMAL and any color write or transfer before it to what GL reads.
    void RecordRelease(VkCommandBuffer cmd);

    // Once the last submit into the image is done: the semaphores for the next to wait for, null for none, and to signal; false after Fail.
    // A render that no Blit bound left its semaphore signaled, which this has to use up so that nothing signals it twice.
    bool BeforeSubmit(VkSemaphore& wait, VkSemaphore& signal);
    // Right after a submit that worked; false after Fail.
    bool AfterSubmit();

    // Binds Texture to the active unit, also when it returns false after Fail; GL waits once per render, on the GPU without a limit on Android, never after a failure.
    bool BindForGL();
    // GL has read the image for the last time so far, once per Blit that bound it; false after Fail.
    bool EndGLUse();

    // Made with the image; usage is color attachment, sampled and transfer source.
    VkImage Image = VK_NULL_HANDLE;
    VkImageView View = VK_NULL_HANDLE;
    // nearest, clamped to the edge, no mipmaps
    GLuint Texture = 0;
    int Width = 0, Height = 0;

private:
    friend class VulkanSharing;
    struct Native;
    VulkanSharedImage(VulkanSharing& sharing);

    VulkanSharing& Sharing;
    std::unique_ptr<Native> N;
};

// What the images need once per device; made after it and destroyed before it, after the images.
class VulkanSharing
{
public:
    // The device extensions sharing needs, static memory.
    static const char* const* DeviceExtensions(u32& count);
    // Whether a GPU can share color images and has the semaphores; any thread, no GL context, nothing logged as a failure.
    static bool CheckDevice(const VulkanApi& vk, VkPhysicalDevice physical);
    // Whether a GPU is the one the current GL context runs on; true for the only one on Android.
    static bool MatchesGL(const VulkanApi& vk, VkPhysicalDevice physical);

    // What the GL side lacks as far as that shows without a GL context, a string literal, or null for nothing; any thread.
    static const char* FindMissing();
    // The first GL extension sharing needs that the current context lacks, null for none, static memory; the desktop only.
    static const char* MissingGLExtension();
    // The texel of each native pixel OpenGL's nearest blit takes from a native-size picture at scale, 1 to 16; GL thread, GL state as before.
    static VkOffset2D BlitTexel(int scale);

    // GL thread; null after Fail, when the GL context or the driver lacks a function.
    static std::unique_ptr<VulkanSharing> New(VulkanDevice& device);
    ~VulkanSharing();
    VulkanSharing(const VulkanSharing&) = delete;
    VulkanSharing& operator=(const VulkanSharing&) = delete;

    // GL thread; exactly this size with undefined content, null after Fail; changes the active unit's GL_TEXTURE_2D binding.
    std::unique_ptr<VulkanSharedImage> CreateImage(int width, int height);

private:
    friend class VulkanSharedImage;
    struct Native;
    VulkanSharing(VulkanDevice& device);

    VulkanDevice& Device;
    std::unique_ptr<Native> N;
};

}

#endif
