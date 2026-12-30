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

// Picks the GPU, makes the device and its memory, and records the first failure

#include "VulkanDevice.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#include "Platform.h"
#include "VulkanShared.h"

namespace melonDS
{

using Platform::Log;
using Platform::LogLevel;

namespace
{

constexpr u32 kMaxGpus = 16;
constexpr u32 kVendorNvidia = 0x10de;
constexpr const char* kValidationLayer = "VK_LAYER_KHRONOS_validation";

// written by the emulator thread, read by any
std::atomic<u64> AllocatedBytes {0};

// What stopped a step of the setup, for VulkanDevice::Fail or IsSupported's log; Where is null when nothing did.
struct Problem
{
    VulkanError Kind = VulkanError::None;
    const char* Where = nullptr;
    int Code = 0;
};

// A GPU that can run the renderer, with what making its device needs.
struct Gpu
{
    VkPhysicalDevice Physical = VK_NULL_HANDLE;
    u32 QueueFamily = 0;
    // VulkanDeviceOptions::HighPriority can be asked for
    bool HasPriority = false;
    VulkanCaps Caps;
};

VulkanError KindOf(VkResult result)
{
    switch (result)
    {
    case VK_SUCCESS:
        return VulkanError::None;
    case VK_TIMEOUT:
        return VulkanError::Timeout;
    case VK_ERROR_DEVICE_LOST:
        return VulkanError::DeviceLost;
    case VK_ERROR_OUT_OF_HOST_MEMORY:
    case VK_ERROR_OUT_OF_DEVICE_MEMORY:
    case VK_ERROR_OUT_OF_POOL_MEMORY:
    case VK_ERROR_FRAGMENTED_POOL:
    case VK_ERROR_MEMORY_MAP_FAILED:
        return VulkanError::OutOfMemory;
    case VK_ERROR_INITIALIZATION_FAILED:
    case VK_ERROR_INCOMPATIBLE_DRIVER:
    case VK_ERROR_LAYER_NOT_PRESENT:
    case VK_ERROR_EXTENSION_NOT_PRESENT:
    case VK_ERROR_FEATURE_NOT_PRESENT:
    case VK_ERROR_FORMAT_NOT_SUPPORTED:
        return VulkanError::NotSupported;
    default:
        return VulkanError::Other;
    }
}

Problem Missing(const char* what)
{
    return {VulkanError::NotSupported, what, 0};
}

Problem ProblemOf(VkResult result, const char* where)
{
    return result == VK_SUCCESS ? Problem {} : Problem {KindOf(result), where, result};
}

// Vulkan's two calls for a list, the first for its length.
template <class T, class Call>
VkResult ReadList(std::vector<T>& items, Call&& call)
{
    u32 count = 0;
    VkResult result = call(&count, nullptr);
    if (result != VK_SUCCESS)
        return result;
    items.resize(count);
    result = call(&count, items.data());
    items.resize(std::min(count, (u32)items.size()));
    return result == VK_INCOMPLETE ? VK_SUCCESS : result;
}

bool HasExtension(const std::vector<VkExtensionProperties>& extensions, const char* name)
{
    return std::any_of(extensions.begin(), extensions.end(), [&](const VkExtensionProperties& e) { return !strcmp(e.extensionName, name); });
}

// The validation layer's extensions, false without the layer.
bool FindValidation(const VulkanApi& vk, std::vector<VkExtensionProperties>& extensions)
{
    std::vector<VkLayerProperties> layers;
    if (ReadList(layers, vk.vkEnumerateInstanceLayerProperties) != VK_SUCCESS)
        return false;
    if (std::none_of(layers.begin(), layers.end(), [](const VkLayerProperties& l) { return !strcmp(l.layerName, kValidationLayer); }))
        return false;
    return ReadList(extensions, [&](u32* count, VkExtensionProperties* items) {
        return vk.vkEnumerateInstanceExtensionProperties(kValidationLayer, count, items);
    }) == VK_SUCCESS;
}

// The layer can call this from a thread of its own, user is VulkanDevice::ValidationErrors.
VKAPI_ATTR VkBool32 VKAPI_CALL OnMessage(VkDebugUtilsMessageSeverityFlagBitsEXT severity, VkDebugUtilsMessageTypeFlagsEXT types,
                                         const VkDebugUtilsMessengerCallbackDataEXT* data, void* user)
{
    const bool error = severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    // the loader's own complaints, about another program's layers for example, are general ones
    if (error && (types & VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT))
        __atomic_fetch_add((u32*)user, 1, __ATOMIC_RELAXED);
    Log(error ? LogLevel::Error : LogLevel::Warn, "Vulkan layer: %s\n", data->pMessage);
    return VK_FALSE;
}

VkDebugUtilsMessengerCreateInfoEXT MessengerInfo(u32* errors)
{
    VkDebugUtilsMessengerCreateInfoEXT info {VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    info.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
    info.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT
        | VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
    info.pfnUserCallback = OnMessage;
    info.pUserData = errors;
    return info;
}

// errors is null without validation, and set to null here when the layer isn't installed.
Problem MakeInstance(const VulkanApi& vk, u32*& errors, VkInstance& instance)
{
    u32 version = 0;
    if (const Problem problem = ProblemOf(vk.vkEnumerateInstanceVersion(&version), "vkEnumerateInstanceVersion"); problem.Where)
        return problem;
    if (version < VK_API_VERSION_1_1)
        return Missing("Vulkan 1.1");

    VkApplicationInfo app {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo info {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    info.pApplicationInfo = &app;

    // set up here as the create call reads them
    const VkBool32 on = VK_TRUE;
    const VkLayerSettingEXT sync {kValidationLayer, "validate_sync", VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &on};
    VkDebugUtilsMessengerCreateInfoEXT messenger = MessengerInfo(errors);
    const VkLayerSettingsCreateInfoEXT settings {VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT, &messenger, 1, &sync};
    const char* extensions[] = {VK_EXT_DEBUG_UTILS_EXTENSION_NAME, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME};
    std::vector<VkExtensionProperties> offered;
    if (errors && FindValidation(vk, offered) && HasExtension(offered, VK_EXT_DEBUG_UTILS_EXTENSION_NAME))
    {
        const bool hasSettings = HasExtension(offered, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        info.pNext = hasSettings ? (const void*)&settings : &messenger;
        info.enabledLayerCount = 1;
        info.ppEnabledLayerNames = &kValidationLayer;
        info.enabledExtensionCount = hasSettings ? 2 : 1;
        info.ppEnabledExtensionNames = extensions;
        Log(LogLevel::Info, "Vulkan: validation is on, %s synchronization\n", hasSettings ? "with" : "without");
    }
    else if (errors)
    {
        errors = nullptr;
        Log(LogLevel::Info, "Vulkan: the validation layer isn't installed\n");
    }

    VkInstance made = VK_NULL_HANDLE;
    const VkResult result = vk.vkCreateInstance(&info, nullptr, &made);
    if (result == VK_SUCCESS)
        instance = made;
    return ProblemOf(result, "vkCreateInstance");
}

// The library to a loaded instance; what was made stays in vk and instance on a problem too.
Problem OpenInstance(VulkanApi& vk, void* library, u32*& errors, VkInstance& instance)
{
    if (const char* missing = vk.Open(library))
        return Missing(missing);
    if (const Problem problem = MakeInstance(vk, errors, instance); problem.Where)
        return problem;
    const char* missing = vk.LoadInstance(instance);
    return missing ? Missing(missing) : Problem {};
}

// Null when it fails, which only costs messages.
VkDebugUtilsMessengerEXT MakeMessenger(const VulkanApi& vk, VkInstance instance, u32* errors)
{
    const auto create = (PFN_vkCreateDebugUtilsMessengerEXT)vk.vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT");
    const VkDebugUtilsMessengerCreateInfoEXT info = MessengerInfo(errors);
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    if (create && create(instance, &info, nullptr, &messenger) == VK_SUCCESS)
        return messenger;
    Log(LogLevel::Warn, "Vulkan: no messages from the validation layer\n");
    return VK_NULL_HANDLE;
}

bool HasFormat(const VulkanApi& vk, VkPhysicalDevice physical, VkFormat format, VkFormatFeatureFlags features)
{
    VkFormatProperties properties {};
    vk.vkGetPhysicalDeviceFormatProperties(physical, format, &properties);
    return (properties.optimalTilingFeatures & features) == features;
}

// What the renderer's images need, and the depth format.
Problem CheckFormats(const VulkanApi& vk, VkPhysicalDevice physical, VulkanCaps& caps)
{
    // the color and attribute images
    if (!HasFormat(vk, physical, kVkColorFormat, VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT
            | VK_FORMAT_FEATURE_TRANSFER_SRC_BIT))
        return Missing("R8G8B8A8_UNORM targets");
    constexpr VkFormatFeatureFlags texture = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_TRANSFER_DST_BIT;
    if (!HasFormat(vk, physical, VK_FORMAT_R8_UINT, texture))
        return Missing("R8_UINT textures");
    if (!HasFormat(vk, physical, VK_FORMAT_A1R5G5B5_UNORM_PACK16, texture))
        return Missing("A1R5G5B5_UNORM_PACK16 textures");

    constexpr VkFormatFeatureFlags depth = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    for (const VkFormat format : {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT})
    {
        if (!HasFormat(vk, physical, format, depth))
            continue;
        caps.DepthFormat = format;
        return {};
    }
    return Missing("a depth and stencil format");
}

// Lowers caps' size to what an image of format can have.
Problem LimitSize(const VulkanApi& vk, VkPhysicalDevice physical, VkFormat format, VkImageUsageFlags usage, VulkanCaps& caps)
{
    const VkPhysicalDeviceImageFormatInfo2 info {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_FORMAT_INFO_2, nullptr, format,
        VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0};
    VkImageFormatProperties2 properties {VK_STRUCTURE_TYPE_IMAGE_FORMAT_PROPERTIES_2};
    const VkResult result = vk.vkGetPhysicalDeviceImageFormatProperties2(physical, &info, &properties);
    if (result != VK_SUCCESS)
        return ProblemOf(result, "vkGetPhysicalDeviceImageFormatProperties2");
    caps.MaxWidth = std::min(caps.MaxWidth, properties.imageFormatProperties.maxExtent.width);
    caps.MaxHeight = std::min(caps.MaxHeight, properties.imageFormatProperties.maxExtent.height);
    return {};
}

Problem ReadLimits(const VulkanApi& vk, VkPhysicalDevice physical, VulkanCaps& caps)
{
    VkPhysicalDeviceProperties properties {};
    vk.vkGetPhysicalDeviceProperties(physical, &properties);
    memcpy(caps.Name, properties.deviceName, sizeof(caps.Name));
    caps.VendorID = properties.vendorID;
    caps.DeviceID = properties.deviceID;
    caps.DriverVersion = properties.driverVersion;
    memcpy(caps.PipelineCacheUUID, properties.pipelineCacheUUID, sizeof(caps.PipelineCacheUUID));

    const VkPhysicalDeviceLimits& limits = properties.limits;
    caps.MaxWidth = std::min({limits.maxImageDimension2D, limits.maxFramebufferWidth, limits.maxViewportDimensions[0]});
    caps.MaxHeight = std::min({limits.maxImageDimension2D, limits.maxFramebufferHeight, limits.maxViewportDimensions[1]});
    const Problem problem = LimitSize(vk, physical, kVkColorFormat,
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, caps);
    if (problem.Where)
        return problem;
    return LimitSize(vk, physical, caps.DepthFormat, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, caps);
}

// The features of extensions the renderer can do without, chained to Features as far as they are used.
struct OptionalFeatures
{
    VkPhysicalDeviceFeatures2 Features {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    VkPhysicalDeviceLineRasterizationFeaturesEXT Lines {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_EXT};
    VkPhysicalDeviceDepthClipControlFeaturesEXT ClipControl {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT};
    VkPhysicalDeviceDepthClipEnableFeaturesEXT ClipEnable {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT};
    VkPhysicalDeviceDepthClampZeroOneFeaturesEXT ClampZeroOne {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT};

    OptionalFeatures() = default;
    OptionalFeatures(const OptionalFeatures&) = delete;
    OptionalFeatures& operator=(const OptionalFeatures&) = delete;

    template <class T>
    void Add(T& feature)
    {
        feature.pNext = Features.pNext;
        Features.pNext = &feature;
    }
};

// independentBlend, which the color and attribute targets need, and whether lines and depth can be as in OpenGL.
Problem CheckFeatures(const VulkanApi& vk, VkPhysicalDevice physical, const std::vector<VkExtensionProperties>& extensions,
                      VulkanDepthRange bestRange, VulkanCaps& caps)
{
    OptionalFeatures optional;
    if (HasExtension(extensions, VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME))
        optional.Add(optional.Lines);
    if (bestRange >= VulkanDepthRange::Control && HasExtension(extensions, VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME))
        optional.Add(optional.ClipControl);
    // the clamp to 0 to 1 is what allows depths outside the viewport's
    if (bestRange >= VulkanDepthRange::ClipOff && HasExtension(extensions, VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME)
        && HasExtension(extensions, VK_EXT_DEPTH_CLAMP_ZERO_ONE_EXTENSION_NAME))
    {
        optional.Add(optional.ClipEnable);
        optional.Add(optional.ClampZeroOne);
    }
    VkPhysicalDeviceFeatures2& features = optional.Features;
    vk.vkGetPhysicalDeviceFeatures2(physical, &features);
    caps.BresenhamLines = optional.Lines.bresenhamLines;
    caps.DepthRange = VulkanDepthRange::ZeroToOne;
    if (optional.ClipControl.depthClipControl)
        caps.DepthRange = VulkanDepthRange::Control;
    else if (optional.ClipEnable.depthClipEnable && optional.ClampZeroOne.depthClampZeroOne)
        caps.DepthRange = VulkanDepthRange::ClipOff;
    return features.features.independentBlend ? Problem {} : Missing("independentBlend");
}

Problem CheckSharing(const VulkanApi& vk, VkPhysicalDevice physical, const std::vector<VkExtensionProperties>& extensions)
{
    u32 count = 0;
    const char* const* names = VulkanSharing::DeviceExtensions(count);
    for (u32 i = 0; i < count; i++)
        if (!HasExtension(extensions, names[i]))
            return Missing(names[i]);
    return VulkanSharing::CheckDevice(vk, physical) ? Problem {} : Missing("sharing images with OpenGL");
}

// The first queue family that draws and computes, which can also copy.
bool FindQueueFamily(const VulkanApi& vk, VkPhysicalDevice physical, u32& family)
{
    constexpr VkQueueFlags wanted = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
    u32 count = 0;
    vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
    std::vector<VkQueueFamilyProperties> families(count);
    vk.vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
    for (family = 0; family < count; family++)
        if (families[family].queueCount && (families[family].queueFlags & wanted) == wanted)
            return true;
    return false;
}

// Before any 1.1 function is called on a GPU, VulkanSharing's included.
bool HasVulkan11(const VulkanApi& vk, VkPhysicalDevice physical)
{
    VkPhysicalDeviceProperties properties {};
    vk.vkGetPhysicalDeviceProperties(physical, &properties);
    return properties.apiVersion >= VK_API_VERSION_1_1;
}

// Everything the renderer needs of a GPU; fills gpu.
Problem CheckGpu(const VulkanApi& vk, VkPhysicalDevice physical, bool share, VulkanDepthRange bestRange, Gpu& gpu)
{
    gpu = {};
    gpu.Physical = physical;
    if (!HasVulkan11(vk, physical))
        return Missing("a GPU with Vulkan 1.1");
    if (!FindQueueFamily(vk, physical, gpu.QueueFamily))
        return Missing("a queue for graphics and compute");

    std::vector<VkExtensionProperties> extensions;
    const VkResult listed = ReadList(extensions, [&](u32* count, VkExtensionProperties* items) {
        return vk.vkEnumerateDeviceExtensionProperties(physical, nullptr, count, items);
    });
    Problem problem = ProblemOf(listed, "vkEnumerateDeviceExtensionProperties");
    if (!problem.Where)
        problem = CheckFeatures(vk, physical, extensions, bestRange, gpu.Caps);
    if (!problem.Where)
        problem = CheckFormats(vk, physical, gpu.Caps);
    if (!problem.Where)
        problem = ReadLimits(vk, physical, gpu.Caps);
    if (!problem.Where && share)
        problem = CheckSharing(vk, physical, extensions);
    // NVIDIA's Windows driver crashes in vkCreateDevice where it should refuse a high priority
    gpu.HasPriority = gpu.Caps.VendorID != kVendorNvidia && HasExtension(extensions, VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);
    return problem;
}

Problem ListGpus(const VulkanApi& vk, VkInstance instance, VkPhysicalDevice (&gpus)[kMaxGpus], u32& count)
{
    count = kMaxGpus;
    const VkResult result = vk.vkEnumeratePhysicalDevices(instance, &count, gpus);
    if (result != VK_SUCCESS && result != VK_INCOMPLETE)
        return ProblemOf(result, "vkEnumeratePhysicalDevices");
    return count ? Problem {} : Missing("a GPU");
}

// options' GPU, or the one the GL context runs on.
Problem PickGpu(const VulkanApi& vk, VkInstance instance, const VulkanDeviceOptions& options, Gpu& gpu)
{
    VkPhysicalDevice gpus[kMaxGpus] {};
    u32 count = 0;
    if (const Problem problem = ListGpus(vk, instance, gpus, count); problem.Where)
        return problem;
    if (!options.ShareWithGL)
        return options.Gpu < count ? CheckGpu(vk, gpus[options.Gpu], false, options.DepthRange, gpu) : Missing("a GPU of that number");

    // a second driver for the same GPU also matches, so a match that can't be used isn't the end
    Problem problem = Missing("Vulkan on OpenGL's GPU");
    bool matched = false;
    for (u32 i = 0; i < count; i++)
    {
        if (!HasVulkan11(vk, gpus[i]) || !VulkanSharing::MatchesGL(vk, gpus[i]))
            continue;
        const Problem found = CheckGpu(vk, gpus[i], true, options.DepthRange, gpu);
        if (!found.Where)
            return found;
        if (!matched)
            problem = found;
        matched = true;
    }
    return problem;
}

// features and queueNext are pNext chains; device is only set when it worked.
VkResult CreateDevice(const VulkanApi& vk, const Gpu& gpu, const void* features, const std::vector<const char*>& extensions, const void* queueNext,
                      VkDevice& device)
{
    const float priority = 1;
    const VkDeviceQueueCreateInfo queue {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, queueNext, 0, gpu.QueueFamily, 1, &priority};
    VkDeviceCreateInfo info {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, features};
    info.queueCreateInfoCount = 1;
    info.pQueueCreateInfos = &queue;
    info.enabledExtensionCount = (u32)extensions.size();
    info.ppEnabledExtensionNames = extensions.data();
    VkDevice made = VK_NULL_HANDLE;
    const VkResult result = vk.vkCreateDevice(gpu.Physical, &info, nullptr, &made);
    if (result == VK_SUCCESS)
        device = made;
    return result;
}

// False when the driver can't or won't, whatever its reason, and the caller then makes a device as without the option.
bool CreateHighPriorityDevice(const VulkanApi& vk, const Gpu& gpu, const void* features, std::vector<const char*> extensions, VkDevice& device)
{
    VkResult result = VK_ERROR_EXTENSION_NOT_PRESENT;
    if (gpu.HasPriority)
    {
        extensions.push_back(VK_EXT_GLOBAL_PRIORITY_EXTENSION_NAME);
        const VkDeviceQueueGlobalPriorityCreateInfoEXT high {VK_STRUCTURE_TYPE_DEVICE_QUEUE_GLOBAL_PRIORITY_CREATE_INFO_EXT, nullptr,
            VK_QUEUE_GLOBAL_PRIORITY_HIGH_EXT};
        result = CreateDevice(vk, gpu, features, extensions, &high, device);
    }
    Log(LogLevel::Info, "VKPRIORITY asked for high, got %s (%d)\n", result == VK_SUCCESS ? "high" : "the default", result);
    return result == VK_SUCCESS;
}

// The device with its functions; device is set on a problem after its creation too.
Problem MakeDevice(VulkanApi& vk, const Gpu& gpu, const VulkanDeviceOptions& options, VkDevice& device)
{
    std::vector<const char*> extensions;
    if (options.ShareWithGL)
    {
        u32 count = 0;
        const char* const* names = VulkanSharing::DeviceExtensions(count);
        extensions.assign(names, names + count);
    }
    OptionalFeatures optional;
    optional.Features.features.independentBlend = VK_TRUE;
    if (gpu.Caps.BresenhamLines)
    {
        extensions.push_back(VK_EXT_LINE_RASTERIZATION_EXTENSION_NAME);
        optional.Lines.bresenhamLines = VK_TRUE;
        optional.Add(optional.Lines);
    }
    if (gpu.Caps.DepthRange == VulkanDepthRange::Control)
    {
        extensions.push_back(VK_EXT_DEPTH_CLIP_CONTROL_EXTENSION_NAME);
        optional.ClipControl.depthClipControl = VK_TRUE;
        optional.Add(optional.ClipControl);
    }
    else if (gpu.Caps.DepthRange == VulkanDepthRange::ClipOff)
    {
        extensions.insert(extensions.end(), {VK_EXT_DEPTH_CLIP_ENABLE_EXTENSION_NAME, VK_EXT_DEPTH_CLAMP_ZERO_ONE_EXTENSION_NAME});
        optional.ClipEnable.depthClipEnable = optional.ClampZeroOne.depthClampZeroOne = VK_TRUE;
        optional.Add(optional.ClipEnable);
        optional.Add(optional.ClampZeroOne);
    }

    if (!options.HighPriority || !CreateHighPriorityDevice(vk, gpu, &optional.Features, extensions, device))
    {
        const Problem problem = ProblemOf(CreateDevice(vk, gpu, &optional.Features, extensions, nullptr, device), "vkCreateDevice");
        if (problem.Where)
            return problem;
    }
    const char* missing = vk.LoadDevice(device);
    return missing ? Missing(missing) : Problem {};
}

const char* NameOf(VulkanError kind)
{
    switch (kind)
    {
    case VulkanError::None:
        return "no error";
    case VulkanError::NotSupported:
        return "not supported";
    case VulkanError::OutOfMemory:
        return "out of memory";
    case VulkanError::DeviceLost:
        return "device lost";
    case VulkanError::Timeout:
        return "timeout";
    case VulkanError::Pipeline:
        return "pipeline";
    case VulkanError::Other:
        break;
    }
    return "other";
}

}

std::unique_ptr<VulkanDevice> VulkanDevice::New(const VulkanDeviceOptions& options)
{
    std::unique_ptr<VulkanDevice> device(new VulkanDevice());
    VulkanApi& vk = device->Vk;
    u32* errors = options.Validation ? &device->ValidationErrors : nullptr;
    Problem problem = OpenInstance(vk, options.Library, errors, device->Instance);
    if (!problem.Where && errors)
        device->Messenger = MakeMessenger(vk, device->Instance, errors);
    Gpu gpu;
    if (!problem.Where)
        problem = PickGpu(vk, device->Instance, options, gpu);
    if (!problem.Where)
        problem = MakeDevice(vk, gpu, options, device->Device);
    if (problem.Where)
    {
        device->Fail(problem.Kind, problem.Where, problem.Code);
        return nullptr;
    }

    device->Physical = gpu.Physical;
    device->QueueFamily = gpu.QueueFamily;
    device->Caps = gpu.Caps;
    vk.vkGetDeviceQueue(device->Device, gpu.QueueFamily, 0, &device->Queue);
    vk.vkGetPhysicalDeviceMemoryProperties(gpu.Physical, &device->MemoryTypes);
    constexpr const char* ranges[] = {"0 to 1", "OpenGL's without clipping", "OpenGL's"};
    Log(LogLevel::Info, "Vulkan: %s, targets up to %ux%u, %s depth, depth range %s, %s lines\n", gpu.Caps.Name, gpu.Caps.MaxWidth, gpu.Caps.MaxHeight,
        gpu.Caps.DepthFormat == VK_FORMAT_D24_UNORM_S8_UINT ? "24-bit" : "32-bit", ranges[(int)gpu.Caps.DepthRange],
        gpu.Caps.BresenhamLines ? "Bresenham" : "default");
    return device;
}

bool VulkanDevice::IsSupported()
{
    VulkanApi vk;
    VkInstance instance = VK_NULL_HANDLE;
    u32* errors = nullptr;
    VkPhysicalDevice gpus[kMaxGpus] {};
    u32 count = 0;
    Problem problem = OpenInstance(vk, nullptr, errors, instance);
    if (!problem.Where)
        problem = ListGpus(vk, instance, gpus, count);
    if (const char* missing = problem.Where ? nullptr : VulkanSharing::FindMissing())
        problem = Missing(missing);
    bool supported = false;
    for (u32 i = 0; i < count && !problem.Where && !supported; i++)
    {
        Gpu gpu;
        const Problem found = CheckGpu(vk, gpus[i], true, VulkanDeviceOptions {}.DepthRange, gpu);
        supported = !found.Where;
        if (!supported)
            Log(LogLevel::Info, "Vulkan: GPU %u can't be used: %s (%d)\n", i, found.Where, found.Code);
    }
    if (problem.Where)
        Log(LogLevel::Info, "Vulkan: can't be used: %s (%d)\n", problem.Where, problem.Code);
    if (instance && vk.vkDestroyInstance)
        vk.vkDestroyInstance(instance, nullptr);
    vk.Close();
    return supported;
}

VulkanDevice::~VulkanDevice()
{
    if (CanDestroy() && Device && Vk.vkDestroyDevice)
        Vk.vkDestroyDevice(Device, nullptr);
    // also when the rest stays, as its messages go to this object
    if (Messenger)
        if (const auto destroy = (PFN_vkDestroyDebugUtilsMessengerEXT)Vk.vkGetInstanceProcAddr(Instance, "vkDestroyDebugUtilsMessengerEXT"))
            destroy(Instance, Messenger, nullptr);
    if (!CanDestroy())
        return;
    if (Instance && Vk.vkDestroyInstance)
        Vk.vkDestroyInstance(Instance, nullptr);
    Vk.Close();
}

bool VulkanDevice::Fail(VulkanError kind, const char* where, int code)
{
    MayBeInUse |= kind == VulkanError::Timeout;
    if (!HasFailed())
    {
        Error = kind;
        ErrorPlace = where;
        Log(LogLevel::Error, "Vulkan: %s: %s (%d)\n", NameOf(kind), where, code);
    }
    return false;
}

bool VulkanDevice::Forgive() noexcept
{
    if (Error == VulkanError::DeviceLost || MayBeInUse)
        return false;
    Error = VulkanError::None;
    ErrorPlace = "";
    return true;
}

bool VulkanDevice::Check(VkResult result, const char* where)
{
    return result == VK_SUCCESS || Fail(KindOf(result), where, result);
}

bool VulkanDevice::WaitFence(VkFence fence, const char* where)
{
    VkResult result = VK_TIMEOUT;
    for (int i = 0; i < kWaitTries && result == VK_TIMEOUT; i++)
        result = Vk.vkWaitForFences(Device, 1, &fence, VK_TRUE, kWaitNs);
    // out of memory for example says nothing about the GPU, only a lost device is done with everything
    MayBeInUse |= result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST;
    return Check(result, where);
}

int VulkanDevice::FindMemoryType(u32 typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred) const noexcept
{
    // types that need a feature, a protected queue or a transient image, so only for a caller that asks for them
    constexpr VkMemoryPropertyFlags special = VK_MEMORY_PROPERTY_LAZILY_ALLOCATED_BIT | VK_MEMORY_PROPERTY_PROTECTED_BIT
        | VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    int fallback = -1;
    for (u32 i = 0; i < MemoryTypes.memoryTypeCount; i++)
    {
        const VkMemoryPropertyFlags flags = MemoryTypes.memoryTypes[i].propertyFlags;
        if (!(typeBits >> i & 1) || (flags & required) != required || (flags & special & ~(required | preferred)))
            continue;
        if ((flags & preferred) == preferred)
            return (int)i;
        if (fallback < 0)
            fallback = (int)i;
    }
    return fallback;
}

VkResult VulkanDevice::AllocateMemory(const VkMemoryAllocateInfo& info, VkDeviceMemory& memory)
{
    const VkResult result = Vk.vkAllocateMemory(Device, &info, nullptr, &memory);
    if (result == VK_SUCCESS)
    {
        Allocations[memory] = info.allocationSize;
        AllocatedBytes += info.allocationSize;
    }
    return result;
}

void VulkanDevice::FreeMemory(VkDeviceMemory memory)
{
    if (!memory)
        return;
    Vk.vkFreeMemory(Device, memory, nullptr);
    const auto found = Allocations.find(memory);
    if (found == Allocations.end())
        return;
    AllocatedBytes -= found->second;
    Allocations.erase(found);
}

u64 VulkanDevice::GetAllocatedBytes() noexcept
{
    return AllocatedBytes;
}

bool VulkanDevice::CreateImage(VulkanImage& image, u32 width, u32 height, VkFormat format, VkImageUsageFlags usage,
                               VkImageAspectFlags aspect, const VkComponentMapping& swizzle)
{
    image = {};
    if (!width || !height || width > Caps.MaxWidth || height > Caps.MaxHeight)
        return Fail(VulkanError::NotSupported, "the size of an image", (int)std::max(width, height));

    VulkanImage made;
    made.Format = format;
    made.Width = width;
    made.Height = height;
    VkImageCreateInfo info {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.usage = usage;
    bool ok = CheckMade(Vk.vkCreateImage(Device, &info, nullptr, &made.Image), made.Image, "vkCreateImage");
    if (ok)
    {
        VkMemoryRequirements needs {};
        Vk.vkGetImageMemoryRequirements(Device, made.Image, &needs);
        const int type = FindMemoryType(needs.memoryTypeBits, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        // its own allocation anyway, and some drivers compress only those they know the image of
        const VkMemoryDedicatedAllocateInfo dedicated {VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr, made.Image};
        const VkMemoryAllocateInfo allocate {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &dedicated, needs.size, (u32)type};
        ok = type >= 0 ? CheckMade(AllocateMemory(allocate, made.Memory), made.Memory, "an image's memory")
                       : Fail(VulkanError::NotSupported, "a memory type for an image");
    }
    ok = ok && Check(Vk.vkBindImageMemory(Device, made.Image, made.Memory, 0), "vkBindImageMemory");
    if (ok)
    {
        const VkImageViewCreateInfo view {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, nullptr, 0, made.Image, VK_IMAGE_VIEW_TYPE_2D, format,
            swizzle, {aspect, 0, 1, 0, 1}};
        ok = CheckMade(Vk.vkCreateImageView(Device, &view, nullptr, &made.View), made.View, "vkCreateImageView");
    }
    if (!ok)
        DestroyImage(made);
    image = made;
    return ok;
}

void VulkanDevice::DestroyImage(VulkanImage& image)
{
    if (CanDestroy())
    {
        if (image.View)
            Vk.vkDestroyImageView(Device, image.View, nullptr);
        if (image.Image)
            Vk.vkDestroyImage(Device, image.Image, nullptr);
        FreeMemory(image.Memory);
    }
    image = {};
}

bool VulkanDevice::CreateBuffer(VulkanBuffer& buffer, VkDeviceSize size, VkBufferUsageFlags usage, BufferKind kind)
{
    buffer = {};
    if (!size)
        return Fail(VulkanError::Other, "a buffer of no size");

    VulkanBuffer made;
    made.Size = size;
    VkBufferCreateInfo info {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = usage;
    bool ok = CheckMade(Vk.vkCreateBuffer(Device, &info, nullptr, &made.Buffer), made.Buffer, "vkCreateBuffer");
    if (ok)
    {
        VkMemoryRequirements needs {};
        Vk.vkGetBufferMemoryRequirements(Device, made.Buffer, &needs);
        constexpr VkMemoryPropertyFlags visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, coherent = VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        const int type = kind == BufferKind::Upload ? FindMemoryType(needs.memoryTypeBits, visible | coherent)
                                                    : FindMemoryType(needs.memoryTypeBits, visible, VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        const VkMemoryAllocateInfo allocate {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, needs.size, (u32)type};
        ok = type >= 0 ? CheckMade(AllocateMemory(allocate, made.Memory), made.Memory, "a buffer's memory")
                       : Fail(VulkanError::NotSupported, "a memory type for a buffer");
        made.Coherent = type < 0 || (MemoryTypes.memoryTypes[type].propertyFlags & coherent);
    }
    ok = ok && Check(Vk.vkBindBufferMemory(Device, made.Buffer, made.Memory, 0), "vkBindBufferMemory");
    ok = ok && Check(Vk.vkMapMemory(Device, made.Memory, 0, VK_WHOLE_SIZE, 0, &made.Mapped), "vkMapMemory");
    if (!ok)
        DestroyBuffer(made);
    buffer = made;
    return ok;
}

void VulkanDevice::DestroyBuffer(VulkanBuffer& buffer)
{
    if (CanDestroy())
    {
        if (buffer.Buffer)
            Vk.vkDestroyBuffer(Device, buffer.Buffer, nullptr);
        // which also unmaps it
        FreeMemory(buffer.Memory);
    }
    buffer = {};
}

bool VulkanDevice::InvalidateBuffer(const VulkanBuffer& buffer)
{
    if (buffer.Coherent)
        return true;
    const VkMappedMemoryRange range {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, buffer.Memory, 0, VK_WHOLE_SIZE};
    return Check(Vk.vkInvalidateMappedMemoryRanges(Device, 1, &range), "vkInvalidateMappedMemoryRanges");
}

}
