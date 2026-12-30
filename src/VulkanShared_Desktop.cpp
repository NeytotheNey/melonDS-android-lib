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

// Windows handles or Linux file descriptors, with a semaphore to OpenGL and a GL fence back

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include "VulkanShared.h"

#include <iterator>
#include <string.h>

#ifdef _WIN32
#include <vulkan/vulkan_win32.h>
#endif

namespace melonDS
{

namespace
{

constexpr VkImageUsageFlags kUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

template <class T>
bool LoadGL(T& function, const char* name)
{
    function = (T)MELONDS_GL_GET_PROC_ADDRESS(name);
    return function;
}

#ifdef _WIN32
using Handle = HANDLE;
constexpr Handle kNoHandle = nullptr;
constexpr VkExternalMemoryHandleTypeFlagBits kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_WIN32_BIT;
constexpr GLenum kGLHandle = GL_HANDLE_TYPE_OPAQUE_WIN32_EXT;
const char* const kDeviceExtensions[] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_WIN32_EXTENSION_NAME};
const char* const kGLExtensions[] = {"GL_EXT_memory_object", "GL_EXT_memory_object_win32", "GL_EXT_semaphore", "GL_EXT_semaphore_win32"};

using MemoryGetInfo = VkMemoryGetWin32HandleInfoKHR;
using SemaphoreGetInfo = VkSemaphoreGetWin32HandleInfoKHR;
constexpr VkStructureType kMemoryGetInfo = VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR;
constexpr VkStructureType kSemaphoreGetInfo = VK_STRUCTURE_TYPE_SEMAPHORE_GET_WIN32_HANDLE_INFO_KHR;
#define VK_EXPORT_FUNCTIONS(X) X(GetMemoryHandle, vkGetMemoryWin32HandleKHR) X(GetSemaphoreHandle, vkGetSemaphoreWin32HandleKHR)
#define GL_IMPORT_FUNCTIONS(X) \
    X(PFNGLIMPORTMEMORYWIN32HANDLEEXTPROC, ImportMemoryHandle, glImportMemoryWin32HandleEXT) \
    X(PFNGLIMPORTSEMAPHOREWIN32HANDLEEXTPROC, ImportSemaphoreHandle, glImportSemaphoreWin32HandleEXT)

// Open as long as the image lives: AMD's GL opens them some time after the import calls, and crashes on a closed one.
void AfterImport(Handle&) {}

void Close(Handle handle)
{
    (void)CloseHandle(handle);
}

bool GetGLLuid(GLubyte* luid)
{
    PFNGLGETUNSIGNEDBYTEVEXTPROC getBytes;
    if (!LoadGL(getBytes, "glGetUnsignedBytevEXT"))
        return false;
    getBytes(GL_DEVICE_LUID_EXT, luid);
    return true;
}
#else
using Handle = int;
constexpr Handle kNoHandle = -1;
constexpr VkExternalMemoryHandleTypeFlagBits kMemoryHandle = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr VkExternalSemaphoreHandleTypeFlagBits kSemaphoreHandle = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT;
constexpr GLenum kGLHandle = GL_HANDLE_TYPE_OPAQUE_FD_EXT;
const char* const kDeviceExtensions[] = {VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME, VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME};
const char* const kGLExtensions[] = {"GL_EXT_memory_object", "GL_EXT_memory_object_fd", "GL_EXT_semaphore", "GL_EXT_semaphore_fd"};

using MemoryGetInfo = VkMemoryGetFdInfoKHR;
using SemaphoreGetInfo = VkSemaphoreGetFdInfoKHR;
constexpr VkStructureType kMemoryGetInfo = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR;
constexpr VkStructureType kSemaphoreGetInfo = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR;
#define VK_EXPORT_FUNCTIONS(X) X(GetMemoryHandle, vkGetMemoryFdKHR) X(GetSemaphoreHandle, vkGetSemaphoreFdKHR)
#define GL_IMPORT_FUNCTIONS(X) \
    X(PFNGLIMPORTMEMORYFDEXTPROC, ImportMemoryHandle, glImportMemoryFdEXT) \
    X(PFNGLIMPORTSEMAPHOREFDEXTPROC, ImportSemaphoreHandle, glImportSemaphoreFdEXT)

// An import that worked owns the descriptor.
void AfterImport(Handle& handle)
{
    handle = kNoHandle;
}

void Close(Handle handle)
{
    (void)close(handle);
}

// Linux has no LUIDs, so Vulkan's isn't valid either and never compared.
bool GetGLLuid(GLubyte*)
{
    return true;
}
#endif

#define X(member, name) constexpr const char* k##member = #name;
VK_EXPORT_FUNCTIONS(X)
#undef X
#define X(type, member, name) constexpr const char* k##member = #name;
GL_IMPORT_FUNCTIONS(X)
#undef X

#define GL_SHARING_FUNCTIONS(X) \
    X(PFNGLCREATEMEMORYOBJECTSEXTPROC, glCreateMemoryObjectsEXT) X(PFNGLDELETEMEMORYOBJECTSEXTPROC, glDeleteMemoryObjectsEXT) \
    X(PFNGLMEMORYOBJECTPARAMETERIVEXTPROC, glMemoryObjectParameterivEXT) X(PFNGLTEXSTORAGEMEM2DEXTPROC, glTexStorageMem2DEXT) \
    X(PFNGLGENSEMAPHORESEXTPROC, glGenSemaphoresEXT) X(PFNGLDELETESEMAPHORESEXTPROC, glDeleteSemaphoresEXT) \
    X(PFNGLWAITSEMAPHOREEXTPROC, glWaitSemaphoreEXT)

// Errors from before a call that is checked aren't its own; the limit is for a lost context, which never runs out of them.
void DropGLErrors()
{
    for (int i = 0; i < 16 && glGetError() != GL_NO_ERROR; i++) {}
}

bool CheckGL(VulkanDevice& device, const char* where)
{
    GLenum error = glGetError();
    return error == GL_NO_ERROR || device.Fail(error == GL_OUT_OF_MEMORY ? VulkanError::OutOfMemory : VulkanError::Other, where, (int)error);
}

// Check for an export, whose handle has no defined value when it fails.
bool CheckExported(VulkanDevice& device, VkResult result, Handle& handle, const char* where)
{
    if (result != VK_SUCCESS)
        handle = kNoHandle;
    return device.Check(result, where);
}

VkImageMemoryBarrier ColorBarrier(VkImage image, VkImageLayout from, VkImageLayout to)
{
    VkImageMemoryBarrier barrier {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.oldLayout = from;
    barrier.newLayout = to;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return barrier;
}

}

struct VulkanSharing::Native
{
#define X(member, name) PFN_##name member = nullptr;
    VK_EXPORT_FUNCTIONS(X)
#undef X
#define X(type, member, name) type member = nullptr;
    GL_IMPORT_FUNCTIONS(X)
#undef X
#define X(type, name) type name = nullptr;
    GL_SHARING_FUNCTIONS(X)
#undef X
};

struct VulkanSharedImage::Native
{
    VkDeviceMemory Memory = VK_NULL_HANDLE;
    // signaled by each submit, waited for by GL
    VkSemaphore Ready = VK_NULL_HANDLE;
    // ours to close until AfterImport says otherwise
    Handle MemoryHandle = kNoHandle, ReadyHandle = kNoHandle;
    GLuint GLMemory = 0, GLReady = 0;
    // after GL's last use, null before the first
    GLsync LastUse = nullptr;
    // a submit signals Ready, and nothing was told to wait for it yet
    bool Signaled = false;
    // GL got commands with the image after LastUse
    bool InGLUse = false;

    bool CreateImage(VulkanSharedImage& image, VkDeviceSize& size);
    bool ImportImage(VulkanSharedImage& image, VkDeviceSize size);
    bool CreateReady(VulkanSharing& sharing);
    // Has GL's next commands wait for the last submit, once per submit.
    void WaitInGL(VulkanSharedImage& image);
    // Puts LastUse behind everything GL got so far; a failure counts as a timeout, as GL may still use the image.
    bool FenceGL(VulkanDevice& device);
    // Waits for LastUse; the same.
    bool WaitForGL(VulkanDevice& device);
};

bool VulkanSharedImage::Native::CreateImage(VulkanSharedImage& image, VkDeviceSize& size)
{
    VulkanDevice& device = image.Sharing.Device;
    const VulkanApi& vk = device.Vk;
    VkExternalMemoryImageCreateInfo external {VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO};
    external.handleTypes = kMemoryHandle;
    VkImageCreateInfo info {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, &external};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = kVkColorFormat;
    info.extent = {(u32)image.Width, (u32)image.Height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = kUsage;
    if (!device.CheckMade(vk.vkCreateImage(device.Device, &info, nullptr, &image.Image), image.Image, "vkCreateImage (shared)"))
        return false;

    VkMemoryRequirements needs;
    vk.vkGetImageMemoryRequirements(device.Device, image.Image, &needs);
    int type = device.FindMemoryType(needs.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type < 0)
        return device.Fail(VulkanError::NotSupported, "a shared image's memory type", (int)needs.memoryTypeBits);
    VkMemoryDedicatedAllocateInfo dedicated {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO};
    dedicated.image = image.Image;
    VkExportMemoryAllocateInfo exported {VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO, &dedicated};
    exported.handleTypes = kMemoryHandle;
    VkMemoryAllocateInfo memory {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &exported};
    memory.allocationSize = size = needs.size;
    memory.memoryTypeIndex = (u32)type;
    if (!device.CheckMade(device.AllocateMemory(memory, Memory), Memory, "vkAllocateMemory (shared)")
        || !device.Check(vk.vkBindImageMemory(device.Device, image.Image, Memory, 0), "vkBindImageMemory (shared)"))
        return false;

    VkImageViewCreateInfo view {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image.Image;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = kVkColorFormat;
    view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    return device.CheckMade(vk.vkCreateImageView(device.Device, &view, nullptr, &image.View), image.View, "vkCreateImageView (shared)");
}

bool VulkanSharedImage::Native::ImportImage(VulkanSharedImage& image, VkDeviceSize size)
{
    VulkanDevice& device = image.Sharing.Device;
    const VulkanSharing::Native& api = *image.Sharing.N;
    MemoryGetInfo get {kMemoryGetInfo};
    get.memory = Memory;
    get.handleType = kMemoryHandle;
    if (!CheckExported(device, api.GetMemoryHandle(device.Device, &get, &MemoryHandle), MemoryHandle, kGetMemoryHandle))
        return false;

    DropGLErrors();
    api.glCreateMemoryObjectsEXT(1, &GLMemory);
    const GLint dedicated = GL_TRUE;
    api.glMemoryObjectParameterivEXT(GLMemory, GL_DEDICATED_MEMORY_OBJECT_EXT, &dedicated);
    api.ImportMemoryHandle(GLMemory, size, kGLHandle, MemoryHandle);
    // checked on its own, as the storage call mustn't get a memory object without memory
    if (!CheckGL(device, kImportMemoryHandle))
        return false;
    AfterImport(MemoryHandle);
    glGenTextures(1, &image.Texture);
    glBindTexture(GL_TEXTURE_2D, image.Texture);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_TILING_EXT, GL_OPTIMAL_TILING_EXT);
    api.glTexStorageMem2DEXT(GL_TEXTURE_2D, 1, GL_RGBA8, image.Width, image.Height, GLMemory, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return CheckGL(device, "glTexStorageMem2DEXT");
}

bool VulkanSharedImage::Native::CreateReady(VulkanSharing& sharing)
{
    VulkanDevice& device = sharing.Device;
    VkExportSemaphoreCreateInfo exported {VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO};
    exported.handleTypes = kSemaphoreHandle;
    VkSemaphoreCreateInfo info {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &exported};
    if (!device.CheckMade(device.Vk.vkCreateSemaphore(device.Device, &info, nullptr, &Ready), Ready, "vkCreateSemaphore (shared)"))
        return false;
    SemaphoreGetInfo get {kSemaphoreGetInfo};
    get.semaphore = Ready;
    get.handleType = kSemaphoreHandle;
    if (!CheckExported(device, sharing.N->GetSemaphoreHandle(device.Device, &get, &ReadyHandle), ReadyHandle, kGetSemaphoreHandle))
        return false;
    DropGLErrors();
    sharing.N->glGenSemaphoresEXT(1, &GLReady);
    sharing.N->ImportSemaphoreHandle(GLReady, kGLHandle, ReadyHandle);
    if (!CheckGL(device, kImportSemaphoreHandle))
        return false;
    AfterImport(ReadyHandle);
    return true;
}

void VulkanSharedImage::Native::WaitInGL(VulkanSharedImage& image)
{
    if (!Signaled)
        return;
    const GLenum layout = GL_LAYOUT_SHADER_READ_ONLY_EXT;
    image.Sharing.N->glWaitSemaphoreEXT(GLReady, 0, nullptr, 1, &image.Texture, &layout);
    Signaled = false;
    InGLUse = true;
}

bool VulkanSharedImage::Native::FenceGL(VulkanDevice& device)
{
    glDeleteSync(LastUse);
    LastUse = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    InGLUse = !LastUse;
    return LastUse || device.Fail(VulkanError::Timeout, "glFenceSync", (int)glGetError());
}

bool VulkanSharedImage::Native::WaitForGL(VulkanDevice& device)
{
    if (!LastUse)
        return true;
    GLenum result = GL_TIMEOUT_EXPIRED;
    for (int i = 0; i < VulkanDevice::kWaitTries && result == GL_TIMEOUT_EXPIRED; i++)
        result = glClientWaitSync(LastUse, GL_SYNC_FLUSH_COMMANDS_BIT, VulkanDevice::kWaitNs);
    if (result != GL_ALREADY_SIGNALED && result != GL_CONDITION_SATISFIED)
        return device.Fail(VulkanError::Timeout, "waiting for OpenGL to finish with a shared image", (int)result);
    glDeleteSync(LastUse);
    LastUse = nullptr;
    return true;
}

VulkanSharedImage::VulkanSharedImage(VulkanSharing& sharing) : Sharing(sharing), N(std::make_unique<Native>()) {}

VulkanSharedImage::~VulkanSharedImage()
{
    VulkanDevice& device = Sharing.Device;
    const VulkanSharing::Native& api = *Sharing.N;
    // also for an image GL never used, as AMD's GL may not have opened the handles yet
    if (!device.CanDestroy() || !N->FenceGL(device) || !N->WaitForGL(device))
        return;
    glDeleteTextures(1, &Texture);
    if (N->GLMemory)
        api.glDeleteMemoryObjectsEXT(1, &N->GLMemory);
    if (N->GLReady)
        api.glDeleteSemaphoresEXT(1, &N->GLReady);
    device.Vk.vkDestroySemaphore(device.Device, N->Ready, nullptr);
    device.Vk.vkDestroyImageView(device.Device, View, nullptr);
    device.Vk.vkDestroyImage(device.Device, Image, nullptr);
    device.FreeMemory(N->Memory);
    for (Handle handle : {N->MemoryHandle, N->ReadyHandle})
    {
        if (handle != kNoHandle)
            Close(handle);
    }
    // so GL lets go of the memory now and not at some later flush
    glFlush();
}

void VulkanSharedImage::RecordAcquire(VkCommandBuffer cmd)
{
    // from UNDEFINED there is nothing to take back from OpenGL's queue family
    VkImageMemoryBarrier barrier = ColorBarrier(Image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    Sharing.Device.Vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

void VulkanSharedImage::RecordRelease(VkCommandBuffer cmd)
{
    VkImageMemoryBarrier barrier = ColorBarrier(Image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    barrier.srcQueueFamilyIndex = Sharing.Device.QueueFamily;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_EXTERNAL;
    Sharing.Device.Vk.vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool VulkanSharedImage::BeforeSubmit(VkSemaphore& wait, VkSemaphore& signal)
{
    wait = signal = VK_NULL_HANDLE;
    VulkanDevice& device = Sharing.Device;
    if (device.HasFailed())
        return false;
    // No Blit bound the last render, and a semaphore can't be signaled twice without a wait between; not Vulkan's, as NVIDIA's GL on Linux then
    // stays a signal behind for good. That render is done, so this holds nothing up.
    N->WaitInGL(*this);
    if ((N->InGLUse && !N->FenceGL(device)) || !N->WaitForGL(device))
        return false;
    signal = N->Ready;
    return true;
}

bool VulkanSharedImage::AfterSubmit()
{
    N->Signaled = true;
    return !Sharing.Device.HasFailed();
}

bool VulkanSharedImage::BindForGL()
{
    // after a failure the signal may never come
    const bool ok = !Sharing.Device.HasFailed();
    if (ok)
        N->WaitInGL(*this);
    glBindTexture(GL_TEXTURE_2D, Texture);
    N->InGLUse = true;
    return ok;
}

bool VulkanSharedImage::EndGLUse()
{
    if (Sharing.Device.HasFailed() || !N->FenceGL(Sharing.Device))
        return false;
    // without it the fence could still be waiting in the context when BeforeSubmit looks
    glFlush();
    return true;
}

const char* const* VulkanSharing::DeviceExtensions(u32& count)
{
    count = (u32)std::size(kDeviceExtensions);
    return kDeviceExtensions;
}

bool VulkanSharing::CheckDevice(const VulkanApi& vk, VkPhysicalDevice physical)
{
    VkPhysicalDeviceExternalImageFormatInfo external {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO};
    external.handleType = kMemoryHandle;
    VkPhysicalDeviceImageFormatInfo2 format {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, &external};
    format.format = kVkColorFormat;
    format.type = VK_IMAGE_TYPE_2D;
    format.tiling = VK_IMAGE_TILING_OPTIMAL;
    format.usage = kUsage;
    VkExternalImageFormatProperties externalProperties {VK_STRUCTURE_TYPE_EXTERNAL_IMAGE_FORMAT_PROPERTIES};
    VkImageFormatProperties2 properties {VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2, &externalProperties};
    if (vk.vkGetPhysicalDeviceImageFormatProperties2(physical, &format, &properties) != VK_SUCCESS
        || !(externalProperties.externalMemoryProperties.externalMemoryFeatures & VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT))
        return false;

    VkPhysicalDeviceExternalSemaphoreInfo semaphore {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_SEMAPHORE_INFO};
    semaphore.handleType = kSemaphoreHandle;
    VkExternalSemaphoreProperties semaphoreProperties {VK_STRUCTURE_TYPE_EXTERNAL_SEMAPHORE_PROPERTIES};
    vk.vkGetPhysicalDeviceExternalSemaphoreProperties(physical, &semaphore, &semaphoreProperties);
    return semaphoreProperties.externalSemaphoreFeatures & VK_EXTERNAL_SEMAPHORE_FEATURE_EXPORTABLE_BIT;
}

const char* VulkanSharing::MissingGLExtension()
{
    bool found[std::size(kGLExtensions)] {};
    GLint count = 0;
    glGetIntegerv(GL_NUM_EXTENSIONS, &count);
    for (GLint i = 0; i < count; i++)
    {
        const char* name = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
        for (size_t e = 0; name && e < std::size(kGLExtensions); e++)
            found[e] |= !strcmp(name, kGLExtensions[e]);
    }
    for (size_t e = 0; e < std::size(kGLExtensions); e++)
    {
        if (!found[e])
            return kGLExtensions[e];
    }
    return nullptr;
}

bool VulkanSharing::MatchesGL(const VulkanApi& vk, VkPhysicalDevice physical)
{
    PFNGLGETUNSIGNEDBYTEI_VEXTPROC getIndexedBytes;
    if (MissingGLExtension() || !LoadGL(getIndexedBytes, "glGetUnsignedBytei_vEXT"))
        return false;
    GLubyte uuid[GL_UUID_SIZE_EXT] {}, luid[GL_LUID_SIZE_EXT] {};
    DropGLErrors();
    getIndexedBytes(GL_DEVICE_UUID_EXT, 0, uuid);
    if (!GetGLLuid(luid) || glGetError() != GL_NO_ERROR)
        return false;
    VkPhysicalDeviceIDProperties id {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
    VkPhysicalDeviceProperties2 properties {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vk.vkGetPhysicalDeviceProperties2(physical, &properties);
    return !memcmp(id.deviceUUID, uuid, sizeof(uuid)) || (id.deviceLUIDValid && !memcmp(id.deviceLUID, luid, sizeof(luid)));
}

const char* VulkanSharing::FindMissing()
{
    // WGL has no functions without a context and the extensions are the context's on Linux too, so MissingGLExtension and New find out
    return nullptr;
}

// Looks at one pixel of a blit of the whole native size, as Mesa's rounding between the two texels depends on the blit's shape.
VkOffset2D VulkanSharing::BlitTexel(int scale)
{
    const VkOffset2D middle {scale / 2, scale / 2};
    // an odd scale has one texel in the middle
    if (scale & 1)
        return middle;

    constexpr GLenum bindings[] = {GL_READ_FRAMEBUFFER_BINDING, GL_DRAW_FRAMEBUFFER_BINDING, GL_TEXTURE_BINDING_2D, GL_PIXEL_UNPACK_BUFFER_BINDING,
        GL_PIXEL_PACK_BUFFER_BINDING};
    GLint before[std::size(bindings)] {};
    for (size_t i = 0; i < std::size(bindings); i++)
        glGetIntegerv(bindings[i], &before[i]);
    const bool scissor = glIsEnabled(GL_SCISSOR_TEST);
    glDisable(GL_SCISSOR_TEST);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);

    constexpr int pixelX = 128, pixelY = 96;
    // that pixel's texels and its right neighbor's, so rows are a multiple of 4 bytes: x in the low 4 bits, y in the high
    u8 texels[2 * 16 * 16];
    for (int i = 0; i < 2 * scale * scale; i++)
        texels[i] = (u8)(i % scale | i / (2 * scale) << 4);

    GLuint textures[2] {}, framebuffers[2] {};
    glGenTextures(2, textures);
    glGenFramebuffers(2, framebuffers);
    for (int i = 0; i < 2; i++)
    {
        const GLenum target = i ? GL_DRAW_FRAMEBUFFER : GL_READ_FRAMEBUFFER;
        const int size = i ? 1 : scale;
        glBindTexture(GL_TEXTURE_2D, textures[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, 256 * size, 192 * size);
        glBindFramebuffer(target, framebuffers[i]);
        glFramebufferTexture2D(target, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, textures[i], 0);
    }
    glBindTexture(GL_TEXTURE_2D, textures[0]);
    glTexSubImage2D(GL_TEXTURE_2D, 0, pixelX * scale, pixelY * scale, 2 * scale, scale, GL_RED, GL_UNSIGNED_BYTE, texels);
    glBlitFramebuffer(0, 0, 256 * scale, 192 * scale, 0, 0, 256, 192, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, framebuffers[1]);
    u8 pixel[4] {};
    glReadPixels(pixelX, pixelY, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);

    glDeleteFramebuffers(2, framebuffers);
    glDeleteTextures(2, textures);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, before[0]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, before[1]);
    glBindTexture(GL_TEXTURE_2D, before[2]);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, before[3]);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, before[4]);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);

    const VkOffset2D texel {pixel[0] & 15, pixel[0] >> 4};
    const auto isNextToMiddle = [scale](int offset) { return offset == scale / 2 - 1 || offset == scale / 2; };
    // anything else is a blit that failed
    return isNextToMiddle(texel.x) && isNextToMiddle(texel.y) ? texel : middle;
}

VulkanSharing::VulkanSharing(VulkanDevice& device) : Device(device), N(std::make_unique<Native>()) {}

VulkanSharing::~VulkanSharing() = default;

std::unique_ptr<VulkanSharing> VulkanSharing::New(VulkanDevice& device)
{
    std::unique_ptr<VulkanSharing> sharing(new VulkanSharing(device));
    Native& api = *sharing->N;
    const char* missing = MissingGLExtension();
#define X(member, name) \
    if (!(api.member = (PFN_##name)device.Vk.vkGetDeviceProcAddr(device.Device, #name))) \
        missing = #name;
    VK_EXPORT_FUNCTIONS(X)
#undef X
#define X(type, member, name) \
    if (!LoadGL(api.member, #name)) \
        missing = #name;
    GL_IMPORT_FUNCTIONS(X)
#undef X
#define X(type, name) \
    if (!LoadGL(api.name, #name)) \
        missing = #name;
    GL_SHARING_FUNCTIONS(X)
#undef X
    if (missing)
    {
        device.Fail(VulkanError::NotSupported, missing);
        return nullptr;
    }
    return sharing;
}

std::unique_ptr<VulkanSharedImage> VulkanSharing::CreateImage(int width, int height)
{
    if (Device.HasFailed())
        return nullptr;
    std::unique_ptr<VulkanSharedImage> image(new VulkanSharedImage(*this));
    image->Width = width;
    image->Height = height;
    VkDeviceSize size = 0;
    if (!image->N->CreateImage(*image, size) || !image->N->ImportImage(*image, size) || !image->N->CreateReady(*this))
        return nullptr;
    return image;
}

}
