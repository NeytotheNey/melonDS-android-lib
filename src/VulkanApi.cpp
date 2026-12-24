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

// Opens the Vulkan library and looks its functions up

#include "VulkanApi.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace melonDS
{

namespace
{

#ifdef _WIN32
void* OpenSystemLibrary()
{
    // from the system folder only, never a file that lies next to a ROM
    return LoadLibraryExA("vulkan-1.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
}

PFN_vkGetInstanceProcAddr FindEntry(void* library)
{
    return (PFN_vkGetInstanceProcAddr)(void*)GetProcAddress((HMODULE)library, "vkGetInstanceProcAddr");
}

void CloseLibrary(void* library)
{
    (void)FreeLibrary((HMODULE)library);
}
#else
void* OpenSystemLibrary()
{
#ifndef __ANDROID__
    // the name without a version often comes with the development package only
    if (void* library = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL))
        return library;
#endif
    return dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
}

PFN_vkGetInstanceProcAddr FindEntry(void* library)
{
    return (PFN_vkGetInstanceProcAddr)dlsym(library, "vkGetInstanceProcAddr");
}

void CloseLibrary(void* library)
{
    (void)dlclose(library);
}
#endif

}

const char* VulkanApi::Open(void* library)
{
    if (!library)
        library = OwnLibrary = OpenSystemLibrary();
    if (!library)
        return "the Vulkan library";
    vkGetInstanceProcAddr = FindEntry(library);
    if (!vkGetInstanceProcAddr)
        return "vkGetInstanceProcAddr";

#define X(name) \
    name = (PFN_##name)vkGetInstanceProcAddr(VK_NULL_HANDLE, #name); \
    if (!name) return #name;
    MELONDS_VK_GLOBAL_FUNCTIONS(X)
#undef X
    return nullptr;
}

const char* VulkanApi::LoadInstance(VkInstance instance)
{
#define X(name) \
    name = (PFN_##name)vkGetInstanceProcAddr(instance, #name); \
    if (!name) return #name;
    MELONDS_VK_INSTANCE_FUNCTIONS(X)
#undef X
    return nullptr;
}

const char* VulkanApi::LoadDevice(VkDevice device)
{
#define X(name) \
    name = (PFN_##name)vkGetDeviceProcAddr(device, #name); \
    if (!name) return #name;
    MELONDS_VK_DEVICE_FUNCTIONS(X)
#undef X
    return nullptr;
}

void VulkanApi::Close()
{
    if (OwnLibrary)
        CloseLibrary(OwnLibrary);
    OwnLibrary = nullptr;
}

}
