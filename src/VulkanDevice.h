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

// The Vulkan instance, GPU, queue and memory, and the one place a failure is recorded

#ifndef VULKANDEVICE_H
#define VULKANDEVICE_H

#include <memory>
#include <unordered_map>

#include "VulkanApi.h"
#include "types.h"

namespace melonDS
{

enum class VulkanError
{
    None,
    NotSupported,
    OutOfMemory,
    DeviceLost,
    Timeout,   // the GPU may still use everything, see VulkanDevice::CanDestroy
    Pipeline,
    Other,     // any other VkResult
};

// How the scene's Z depth is rounded, which decides near ties; the last one the GPU has is used, and RenderVert.glsl has the numbers.
enum class VulkanDepthRange : s32
{
    ZeroToOne,  // Vulkan's own way, clip space z from 0 to w
    ClipOff,    // as OpenGL, z from -w to w: on a viewport of depth 0.5 to 1, with nothing clipped by depth
    Control,    // as OpenGL, by VK_EXT_depth_clip_control
};

struct VulkanDeviceOptions
{
    // a custom driver's handle, or null for the system's library; not closed here
    void* Library = nullptr;
    // picks the GPU of the current GL context and enables what VulkanSharing needs; false for tests and tools without GL
    bool ShareWithGL = true;
    // without ShareWithGL: which GPU in vkEnumeratePhysicalDevices' order
    u32 Gpu = 0;
    // the validation layer with its messages in the log, when it is installed
    bool Validation = false;
    // the best one to use, so that tests reach the others
    VulkanDepthRange DepthRange = VulkanDepthRange::Control;
    // asks for a queue the GPU prefers over other programs' work; without it where the driver says no
    bool HighPriority = false;
};

struct VulkanCaps
{
    char Name[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE] {};
    // what a saved pipeline cache is good for
    u32 VendorID = 0, DeviceID = 0, DriverVersion = 0;
    u8 PipelineCacheUUID[VK_UUID_SIZE] {};
    // the largest target, of the image, framebuffer and viewport limits
    u32 MaxWidth = 0, MaxHeight = 0;
    // D24S8, or D32S8 where it is missing (AMD on the desktop)
    VkFormat DepthFormat = VK_FORMAT_UNDEFINED;
    // VK_EXT_line_rasterization is on with bresenhamLines, which is how OpenGL draws lines
    bool BresenhamLines = false;
    VulkanDepthRange DepthRange = VulkanDepthRange::ZeroToOne;
};

// The color images', shared with OpenGL or not; the compositor reads GL_RGBA8.
constexpr VkFormat kVkColorFormat = VK_FORMAT_R8G8B8A8_UNORM;

// An image with its own memory and one view; a default one is empty.
struct VulkanImage
{
    VkImage Image = VK_NULL_HANDLE;
    VkDeviceMemory Memory = VK_NULL_HANDLE;
    VkImageView View = VK_NULL_HANDLE;
    VkFormat Format = VK_FORMAT_UNDEFINED;
    u32 Width = 0, Height = 0;
};

// A buffer with its own memory, mapped for its whole life.
struct VulkanBuffer
{
    VkBuffer Buffer = VK_NULL_HANDLE;
    VkDeviceMemory Memory = VK_NULL_HANDLE;
    VkDeviceSize Size = 0;
    void* Mapped = nullptr;
    bool Coherent = true;
};

// One thread's, the emulator thread for the renderer's: Fail, Forgive, memory and the queue; the depth thread only reads Vk, Device and Caps. Its owner destroys everything made from it first.
class VulkanDevice
{
public:
    // Null when any part is missing, which is logged; with ShareWithGL the GL context has to be current.
    static std::unique_ptr<VulkanDevice> New(const VulkanDeviceOptions& options);
    // Whether the renderer can run here, as far as that shows without a GL context: any thread, up to a few hundred ms, the caller keeps the answer.
    static bool IsSupported();
    // Leaves everything in place when CanDestroy is false.
    ~VulkanDevice();
    VulkanDevice(const VulkanDevice&) = delete;
    VulkanDevice& operator=(const VulkanDevice&) = delete;

    // Always false; the first failure is logged with where and code and stays, where is a string literal.
    bool Fail(VulkanError kind, const char* where, int code = 0);
    // true for VK_SUCCESS, else fails with the kind of result.
    bool Check(VkResult result, const char* where);
    // Check for a call that makes handle, which has no defined value when it fails and is null then.
    template <class Handle>
    bool CheckMade(VkResult result, Handle& handle, const char* where)
    {
        if (result != VK_SUCCESS)
            handle = {};
        return Check(result, where);
    }
    [[nodiscard]] bool HasFailed() const noexcept { return Error != VulkanError::None; }
    [[nodiscard]] VulkanError GetError() const noexcept { return Error; }
    // The first failure's where, or an empty string.
    [[nodiscard]] const char* GetErrorPlace() const noexcept { return ErrorPlace; }
    // False after a wait that failed with the device not lost: every Destroy in the renderer then leaves its Vulkan objects alone.
    [[nodiscard]] bool CanDestroy() const noexcept { return !MayBeInUse; }

    // Takes back a failure to make something the renderer can do without, whose parts the caller destroys; false when it is worse than that.
    bool Forgive() noexcept;

    // Waits up to kWaitNs kWaitTries times, also after an earlier failure; false after Fail.
    bool WaitFence(VkFence fence, const char* where);
    static constexpr u64 kWaitNs = 1000000000;
    // more than once, as a PC that slept during a wait or a slow driver isn't a GPU that hangs
    static constexpr int kWaitTries = 2;

    // All GPU memory goes through these two, the shared images' as well, so that GetAllocatedBytes has it; FreeMemory takes null.
    VkResult AllocateMemory(const VkMemoryAllocateInfo& info, VkDeviceMemory& memory);
    void FreeMemory(VkDeviceMemory memory);
    // What every device in this process holds now: any thread.
    [[nodiscard]] static u64 GetAllocatedBytes() noexcept;

    // A memory type of typeBits with all of required, with preferred too if there is one; -1 without failing when there is none.
    [[nodiscard]] int FindMemoryType(u32 typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0) const noexcept;

    // A 2D image in device memory with undefined content; false after Fail, with image empty; the caller destroys it.
    bool CreateImage(VulkanImage& image, u32 width, u32 height, VkFormat format, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                     const VkComponentMapping& swizzle = {});
    // image is empty after; the GPU has to be done with it.
    void DestroyImage(VulkanImage& image);

    // Upload is written by the CPU and never needs a flush; Readback is cached where possible and needs InvalidateBuffer.
    enum class BufferKind { Upload, Readback };
    // Mapped memory with undefined content; false after Fail, with buffer empty; the caller destroys it.
    bool CreateBuffer(VulkanBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, BufferKind kind);
    // As DestroyImage.
    void DestroyBuffer(VulkanBuffer& buffer);
    // Makes the GPU's finished writes to a Readback buffer visible to the CPU; false after Fail.
    bool InvalidateBuffer(const VulkanBuffer& buffer);

    // Set by New and only read after it.
    VulkanApi Vk;
    VkInstance Instance = VK_NULL_HANDLE;
    VkPhysicalDevice Physical = VK_NULL_HANDLE;
    VkDevice Device = VK_NULL_HANDLE;
    // one queue for graphics and compute, for all submits
    VkQueue Queue = VK_NULL_HANDLE;
    u32 QueueFamily = 0;
    VulkanCaps Caps;
    // errors the validation layer reported so far, for the tests
    u32 ValidationErrors = 0;

private:
    VulkanDevice() = default;

    VulkanError Error = VulkanError::None;
    const char* ErrorPlace = "";
    bool MayBeInUse = false;
    VkPhysicalDeviceMemoryProperties MemoryTypes {};
    std::unordered_map<VkDeviceMemory, VkDeviceSize> Allocations;
    VkDebugUtilsMessengerEXT Messenger = VK_NULL_HANDLE;
};

}

#endif
