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

// Android hardware buffers, with sync files between the two APIs

#include "VulkanShared.h"

#include <cstring>
#include <iterator>

#include <unistd.h>

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2ext.h>
#include <android/hardware_buffer.h>
#include <vulkan/vulkan_android.h>

namespace melonDS
{

namespace
{

constexpr const char* kDeviceExtensions[] = {VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
    VK_EXT_QUEUE_FAMILY_FOREIGN_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
constexpr VkImageUsageFlags kImageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
constexpr VkExternalMemoryHandleTypeFlagBits kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
constexpr VkExternalSemaphoreHandleTypeFlagBits kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT;
constexpr EGLTimeKHR kReadWaitNs = VulkanDevice::kWaitNs * VulkanDevice::kWaitTries;
constexpr VkImageSubresourceRange kWholeImage {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

// eglQueryString of the driver itself, which the NDK's headers lack
using QueryDriverString = const char* (EGLAPIENTRYP)(EGLDisplay display, EGLint name);

bool HasWord(const char* list, const char* word)
{
    const size_t length = strlen(word);
    for (const char* at = list; at && (at = strstr(at, word)); at += length)
        if ((at == list || at[-1] == ' ') && (at[length] == ' ' || at[length] == '\0'))
            return true;
    return false;
}

// Whether a hardware buffer can become a color image; usage gets the bits the driver wants on the buffer.
bool CanImportBuffers(const VulkanApi& vk, VkPhysicalDevice physical, u64& usage)
{
    const VkPhysicalDeviceExternalImageFormatInfo external {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO, nullptr, kMemoryHandle};
    const VkPhysicalDeviceImageFormatInfo2 info {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &external, kVkColorFormat,
        VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, kImageUsage, 0};
    VkAndroidHardwareBufferUsageANDROID wanted {VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_USAGE_ANDROID};
    VkExternalImageFormatProperties shared {VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES, &wanted};
    VkImageFormatProperties2 properties {VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &shared};
    if (vk.vkGetPhysicalDeviceImageFormatProperties2(physical, &info, &properties) != VK_SUCCESS)
        return false;
    usage = wanted.androidHardwareBufferUsage;
    const VkExternalMemoryProperties& memory = shared.externalMemoryProperties;
    return (memory.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT) && (memory.compatibleHandleTypes & kMemoryHandle);
}

bool CanShareSemaphores(const VulkanApi& vk, VkPhysicalDevice physical)
{
    const VkPhysicalDeviceExternalSemaphoreInfo info {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO, nullptr, kSemaphoreHandle};
    VkExternalSemaphoreProperties properties {VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    vk.vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &info, &properties);
    constexpr VkExternalSemaphoreFeatureFlags both = VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_SEMAPHORE_FEATURE_IMPORTABLE_BIT;
    return (properties.externalSemaphoreFeatures & both) == both;
}

VkImageMemoryBarrier Barrier(VkImage image, VkImageLayout from, VkImageLayout to)
{
    VkImageMemoryBarrier barrier {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = kWholeImage;
    return barrier;
}

}

struct VulkanSharing::Native
{
    EGLDisplay Display = EGL_NO_DISPLAY;
    // what the driver wants, Adreno's compressed layout for one, on top of what the image needs
    u64 BufferUsage = AHARDWAREBUFFER_USAGE_GPU_COLOR_OUTPUT | AHARDWAREBUFFER_USAGE_GPU_SAMPLED_IMAGE;

    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC ImageTargetTexture = nullptr;
    // the NDK's stub library lacks this one
    PFNEGLDUPNATIVEFENCEFDANDROIDPROC DupNativeFenceFd = nullptr;
    PFN_vkGetAndroidHardwareBufferPropertiesANDROID GetBufferProperties = nullptr;
    PFN_vkImportSemaphoreFdKHR ImportSemaphoreFd = nullptr;
    PFN_vkGetSemaphoreFdKHR GetSemaphoreFd = nullptr;

    bool OpenVulkan(VulkanDevice& device);
    // Everything of Display's that takes no context; what is missing, a string literal, or null.
    const char* LoadEgl();
    bool OpenEgl(VulkanDevice& device);
};

struct VulkanSharedImage::Native
{
    AHardwareBuffer* Buffer = nullptr;
    VkDeviceMemory Memory = VK_NULL_HANDLE;
    EGLImageKHR EglImage = EGL_NO_IMAGE_KHR;
    // the next submit's: Released has GL's last read, Drawn is exported right after
    VkSemaphore Released = VK_NULL_HANDLE;
    VkSemaphore Drawn = VK_NULL_HANDLE;
    // the last render's end until GL waits for it, -1 for nothing to wait for
    int DrawnFd = -1;
    EGLSyncKHR LastRead = EGL_NO_SYNC_KHR;

    void CloseDrawnFd();
    static bool CreateVulkanImage(VulkanSharedImage& image);
    static bool ImportMemory(VulkanSharedImage& image);
    static bool CreateSemaphores(VulkanSharedImage& image);
    static bool CreateTexture(VulkanSharedImage& image);
    static bool ImportLastRead(VulkanSharedImage& image, VkSemaphore& wait);
    static bool WaitInGL(VulkanSharedImage& image);
};

void VulkanSharedImage::Native::CloseDrawnFd()
{
    if (DrawnFd >= 0)
        (void)close(DrawnFd);
    DrawnFd = -1;
}

bool VulkanSharedImage::Native::CreateVulkanImage(VulkanSharedImage& image)
{
    VulkanDevice& device = image.Sharing.Device;
    AHardwareBuffer_Desc desc {};
    desc.width = (u32)image.Width;
    desc.height = (u32)image.Height;
    desc.layers = 1;
    desc.format = AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM;
    desc.usage = image.Sharing.N->BufferUsage;
    if (const int error = AHardwareBuffer_allocate(&desc, &image.N->Buffer))
    {
        image.N->Buffer = nullptr;
        return device.Fail(VulkanError::OutOfMemory, "AHardwareBuffer_allocate", error);
    }

    const VkExternalMemoryImageCreateInfo external {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, nullptr, kMemoryHandle};
    VkImageCreateInfo info {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &external};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = kVkColorFormat;
    info.extent = {desc.width, desc.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = kImageUsage;
    VkImage made = VK_NULL_HANDLE;
    if (!device.Check(device.Vk.vkCreateImage(device.Device, &info, nullptr, &made), "vkCreateImage (shared)"))
        return false;
    image.Image = made;
    if (!ImportMemory(image))
        return false;

    VkImageViewCreateInfo view {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.Image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = kVkColorFormat;
    view.subresourceRange = kWholeImage;
    VkImageView madeView = VK_NULL_HANDLE;
    if (!device.Check(device.Vk.vkCreateImageView(device.Device, &view, nullptr, &madeView), "vkCreateImageView (shared)"))
        return false;
    image.View = madeView;
    return true;
}

bool VulkanSharedImage::Native::ImportMemory(VulkanSharedImage& image)
{
    VulkanDevice& device = image.Sharing.Device;
    VkAndroidHardwareBufferFormatPropertiesANDROID format {VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID};
    VkAndroidHardwareBufferPropertiesANDROID properties {VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID, &format};
    if (!device.Check(image.Sharing.N->GetBufferProperties(device.Device, image.N->Buffer, &properties), "the hardware buffer's properties"))
        return false;
    if (format.format != kVkColorFormat || !properties.memoryTypeBits)
        return device.Fail(VulkanError::NotSupported, "the hardware buffer's format", format.format);

    const VkMemoryDedicatedAllocateInfo dedicated {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, image.Image, VK_NULL_HANDLE};
    const VkImportAndroidHardwareBufferInfoANDROID import {VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID, &dedicated, image.N->Buffer};
    const VkMemoryAllocateInfo info {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &import, properties.allocationSize,
        (u32)__builtin_ctz(properties.memoryTypeBits)};
    VkDeviceMemory memory = VK_NULL_HANDLE;
    if (!device.Check(device.AllocateMemory(info, memory), "vkAllocateMemory (shared)"))
        return false;
    image.N->Memory = memory;
    return device.Check(device.Vk.vkBindImageMemory(device.Device, image.Image, memory, 0), "vkBindImageMemory (shared)");
}

bool VulkanSharedImage::Native::CreateSemaphores(VulkanSharedImage& image)
{
    VulkanDevice& device = image.Sharing.Device;
    const VkExportSemaphoreCreateInfo exported {VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO, nullptr, kSemaphoreHandle};
    VkSemaphoreCreateInfo info {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore made = VK_NULL_HANDLE;
    if (!device.Check(device.Vk.vkCreateSemaphore(device.Device, &info, nullptr, &made), "vkCreateSemaphore"))
        return false;
    image.N->Released = made;
    info.pNext = &exported;
    if (!device.Check(device.Vk.vkCreateSemaphore(device.Device, &info, nullptr, &made), "vkCreateSemaphore (export)"))
        return false;
    image.N->Drawn = made;
    return true;
}

bool VulkanSharedImage::Native::CreateTexture(VulkanSharedImage& image)
{
    VulkanDevice& device = image.Sharing.Device;
    const VulkanSharing::Native& sharing = *image.Sharing.N;
    const EGLClientBuffer client = eglGetNativeClientBufferANDROID(image.N->Buffer);
    if (!client)
        return device.Fail(VulkanError::Other, "eglGetNativeClientBufferANDROID", eglGetError());
    const EGLint attributes[] = {EGL_IMAGE_PRESERVED_KHR, EGL_TRUE, EGL_NONE};
    image.N->EglImage = eglCreateImageKHR(sharing.Display, EGL_NO_CONTEXT, EGL_NATIVE_BUFFER_ANDROID, client, attributes);
    if (image.N->EglImage == EGL_NO_IMAGE_KHR)
        return device.Fail(VulkanError::Other, "eglCreateImageKHR", eglGetError());

    // older errors aren't this function's; a lost context reports them forever
    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}
    glGenTextures(1, &image.Texture);
    glBindTexture(GL_TEXTURE_2D, image.Texture);
    sharing.ImageTargetTexture(GL_TEXTURE_2D, (GLeglImageOES)image.N->EglImage);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const GLenum error = glGetError();
    return error == GL_NO_ERROR || device.Fail(VulkanError::Other, "the shared image's texture", (int)error);
}

// Hands GL's last read to Released and sets wait to it, for the next submit; wait stays as it is when the read is already done.
bool VulkanSharedImage::Native::ImportLastRead(VulkanSharedImage& image, VkSemaphore& wait)
{
    VulkanDevice& device = image.Sharing.Device;
    const VulkanSharing::Native& sharing = *image.Sharing.N;
    // there is no fd before a flush, which the frontend has mostly done by now
    int fd = sharing.DupNativeFenceFd(sharing.Display, image.N->LastRead);
    if (fd == EGL_NO_NATIVE_FENCE_FD_ANDROID)
    {
        glFlush();
        fd = sharing.DupNativeFenceFd(sharing.Display, image.N->LastRead);
    }
    const EGLint error = eglGetError();
    // a driver may have no fd for a read that is already done
    const bool done = fd == EGL_NO_NATIVE_FENCE_FD_ANDROID
        && eglClientWaitSyncKHR(sharing.Display, image.N->LastRead, 0, kReadWaitNs) == EGL_CONDITION_SATISFIED_KHR;
    eglDestroySyncKHR(sharing.Display, image.N->LastRead);
    image.N->LastRead = EGL_NO_SYNC_KHR;
    if (fd == EGL_NO_NATIVE_FENCE_FD_ANDROID)
        return done || device.Fail(VulkanError::Other, "eglDupNativeFenceFDANDROID", error);

    const VkImportSemaphoreFdInfoKHR info {VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR, nullptr, image.N->Released,
        VK_SEMAPHORE_IMPORT_TEMPORARY_BIT, kSemaphoreHandle, fd};
    const VkResult result = sharing.ImportSemaphoreFd(device.Device, &info);
    // Vulkan owns it only when the import worked
    if (result != VK_SUCCESS)
        (void)close(fd);
    else
        wait = image.N->Released;
    return device.Check(result, "vkImportSemaphoreFdKHR");
}

// Queues the wait on the GPU, where EGL has no limit for it; the CPU doesn't block.
bool VulkanSharedImage::Native::WaitInGL(VulkanSharedImage& image)
{
    VulkanDevice& device = image.Sharing.Device;
    const EGLDisplay display = image.Sharing.N->Display;
    const EGLint attributes[] = {EGL_SYNC_NATIVE_FENCE_FD_ANDROID, image.N->DrawnFd, EGL_NONE};
    const EGLSyncKHR drawn = eglCreateSyncKHR(display, EGL_SYNC_NATIVE_FENCE_ANDROID, attributes);
    if (drawn == EGL_NO_SYNC_KHR)
        return device.Fail(VulkanError::Other, "eglCreateSyncKHR (import)", eglGetError());
    // the sync owns it now
    image.N->DrawnFd = -1;
    const EGLint waited = eglWaitSyncKHR(display, drawn, 0);
    const EGLint error = eglGetError();
    eglDestroySyncKHR(display, drawn);
    return waited == EGL_TRUE || device.Fail(VulkanError::Other, "eglWaitSyncKHR", error);
}

VulkanSharedImage::VulkanSharedImage(VulkanSharing& sharing) : Sharing(sharing), N(std::make_unique<Native>()) {}

// Doesn't wait for GL, which keeps the buffer's memory until its own commands are done.
VulkanSharedImage::~VulkanSharedImage()
{
    const EGLDisplay display = Sharing.N->Display;
    glDeleteTextures(1, &Texture);
    if (N->EglImage != EGL_NO_IMAGE_KHR)
        eglDestroyImageKHR(display, N->EglImage);
    if (N->LastRead != EGL_NO_SYNC_KHR)
        eglDestroySyncKHR(display, N->LastRead);
    N->CloseDrawnFd();

    VulkanDevice& device = Sharing.Device;
    if (device.CanDestroy())
    {
        device.Vk.vkDestroySemaphore(device.Device, N->Released, nullptr);
        device.Vk.vkDestroySemaphore(device.Device, N->Drawn, nullptr);
        device.Vk.vkDestroyImageView(device.Device, View, nullptr);
        device.Vk.vkDestroyImage(device.Device, Image, nullptr);
        device.FreeMemory(N->Memory);
    }
    // imported memory has its own reference
    if (N->Buffer)
        AHardwareBuffer_release(N->Buffer);
}

void VulkanSharedImage::RecordAcquire(VkCommandBuffer cmd)
{
    constexpr VkPipelineStageFlags stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    // from undefined, so nothing has to come back from GL's side
    VkImageMemoryBarrier barrier = Barrier(Image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    Sharing.Device.Vk.vkCmdPipelineBarrier(cmd, stage, stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void VulkanSharedImage::RecordRelease(VkCommandBuffer cmd)
{
    VkImageMemoryBarrier barrier = Barrier(Image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.srcQueueFamilyIndex = Sharing.Device.QueueFamily;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_FOREIGN_EXT;
    Sharing.Device.Vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool VulkanSharedImage::BeforeSubmit(VkSemaphore& wait, VkSemaphore& signal)
{
    wait = signal = VK_NULL_HANDLE;
    if (Sharing.Device.HasFailed())
        return false;
    if (N->LastRead != EGL_NO_SYNC_KHR && !Native::ImportLastRead(*this, wait))
        return false;
    signal = N->Drawn;
    return true;
}

bool VulkanSharedImage::AfterSubmit()
{
    // of a render no Blit read
    N->CloseDrawnFd();
    const VkSemaphoreGetFdInfoKHR info {VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR, nullptr, N->Drawn, kSemaphoreHandle};
    int fd = -1;
    if (!Sharing.Device.Check(Sharing.N->GetSemaphoreFd(Sharing.Device.Device, &info, &fd), "vkGetSemaphoreFdKHR"))
        return false;
    // -1 for a render that is already done
    N->DrawnFd = fd;
    return true;
}

bool VulkanSharedImage::BindForGL()
{
    if (N->DrawnFd >= 0 && !Sharing.Device.HasFailed())
        (void)Native::WaitInGL(*this);
    // after the wait, as GL sees another API's changes from the next bind on
    glBindTexture(GL_TEXTURE_2D, Texture);
    return !Sharing.Device.HasFailed();
}

bool VulkanSharedImage::EndGLUse()
{
    if (Sharing.Device.HasFailed())
        return false;
    // of several Blits from one render only the last counts
    if (N->LastRead != EGL_NO_SYNC_KHR)
        eglDestroySyncKHR(Sharing.N->Display, N->LastRead);
    N->LastRead = eglCreateSyncKHR(Sharing.N->Display, EGL_SYNC_NATIVE_FENCE_ANDROID, nullptr);
    return N->LastRead != EGL_NO_SYNC_KHR || Sharing.Device.Fail(VulkanError::Other, "eglCreateSyncKHR", eglGetError());
}

bool VulkanSharing::Native::OpenVulkan(VulkanDevice& device)
{
    const VulkanApi& vk = device.Vk;
    u64 usage = 0;
    if (!CanImportBuffers(vk, device.Physical, usage))
        return device.Fail(VulkanError::NotSupported, "hardware buffers as images");
    BufferUsage |= usage;
    GetBufferProperties = (PFN_vkGetAndroidHardwareBufferPropertiesANDROID)vk.vkGetDeviceProcAddr(device.Device,
        "vkGetAndroidHardwareBufferPropertiesANDROID");
    ImportSemaphoreFd = (PFN_vkImportSemaphoreFdKHR)vk.vkGetDeviceProcAddr(device.Device, "vkImportSemaphoreFdKHR");
    GetSemaphoreFd = (PFN_vkGetSemaphoreFdKHR)vk.vkGetDeviceProcAddr(device.Device, "vkGetSemaphoreFdKHR");
    return (GetBufferProperties && ImportSemaphoreFd && GetSemaphoreFd)
        || device.Fail(VulkanError::NotSupported, "Vulkan's sharing functions");
}

const char* VulkanSharing::Native::LoadEgl()
{
    const char* extensions = eglQueryString(Display, EGL_EXTENSIONS);
    // Android's list leaves out native fences on the Shield TV, and the driver's never has the client buffers, which are Android's own
    const auto queryDriver = (QueryDriverString)eglGetProcAddress("eglQueryStringImplementationANDROID");
    const char* driverExtensions = queryDriver ? queryDriver(Display, EGL_EXTENSIONS) : nullptr;
    for (const char* name : {"EGL_ANDROID_native_fence_sync", "EGL_KHR_wait_sync", "EGL_ANDROID_get_native_client_buffer",
                             "EGL_ANDROID_image_native_buffer"})
        if (!HasWord(extensions, name) && !HasWord(driverExtensions, name))
            return name;
    ImageTargetTexture = (PFNGLEGLIMAGETARGETTEXTURE2DOESPROC)eglGetProcAddress("glEGLImageTargetTexture2DOES");
    if (!ImageTargetTexture)
        return "glEGLImageTargetTexture2DOES";
    DupNativeFenceFd = (PFNEGLDUPNATIVEFENCEFDANDROIDPROC)eglGetProcAddress("eglDupNativeFenceFDANDROID");
    return DupNativeFenceFd ? nullptr : "eglDupNativeFenceFDANDROID";
}

bool VulkanSharing::Native::OpenEgl(VulkanDevice& device)
{
    Display = eglGetCurrentDisplay();
    if (Display == EGL_NO_DISPLAY)
        return device.Fail(VulkanError::NotSupported, "an EGL context");
    if (const char* missing = LoadEgl())
        return device.Fail(VulkanError::NotSupported, missing);
    return HasWord((const char*)glGetString(GL_EXTENSIONS), "GL_OES_EGL_image")
        || device.Fail(VulkanError::NotSupported, "GL_OES_EGL_image");
}

const char* const* VulkanSharing::DeviceExtensions(u32& count)
{
    count = (u32)std::size(kDeviceExtensions);
    return kDeviceExtensions;
}

bool VulkanSharing::CheckDevice(const VulkanApi& vk, VkPhysicalDevice physical)
{
    u64 usage = 0;
    return CanImportBuffers(vk, physical, usage) && CanShareSemaphores(vk, physical);
}

bool VulkanSharing::MatchesGL(const VulkanApi& vk, VkPhysicalDevice physical)
{
    return true;
}

const char* VulkanSharing::FindMissing()
{
    Native egl;
    egl.Display = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    // never terminated, as the UI's renderer uses the same display
    if (egl.Display == EGL_NO_DISPLAY || !eglInitialize(egl.Display, nullptr, nullptr))
        return "an EGL display";
    return egl.LoadEgl();
}

VkOffset2D VulkanSharing::BlitTexel(int scale)
{
    return {scale / 2, scale / 2};
}

VulkanSharing::VulkanSharing(VulkanDevice& device) : Device(device), N(std::make_unique<Native>()) {}

VulkanSharing::~VulkanSharing() = default;

std::unique_ptr<VulkanSharing> VulkanSharing::New(VulkanDevice& device)
{
    std::unique_ptr<VulkanSharing> sharing(new VulkanSharing(device));
    if (!sharing->N->OpenVulkan(device) || !sharing->N->OpenEgl(device))
        return nullptr;
    return sharing;
}

std::unique_ptr<VulkanSharedImage> VulkanSharing::CreateImage(int width, int height)
{
    using ImageNative = VulkanSharedImage::Native;
    std::unique_ptr<VulkanSharedImage> image(new VulkanSharedImage(*this));
    image->Width = width;
    image->Height = height;
    if (!ImageNative::CreateVulkanImage(*image) || !ImageNative::CreateSemaphores(*image) || !ImageNative::CreateTexture(*image))
        return nullptr;
    return image;
}

}
