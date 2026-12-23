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

// Textures decoded on the CPU, so the Vulkan renderer's shaders need one or two fetches a pixel; no Vulkan calls

#ifndef GPU3D_VULKAN_TEXELHEAP_H
#define GPU3D_VULKAN_TEXELHEAP_H

#include <memory>
#include <vector>

#include "GPU3D_OpenGLTexHeap.h"
#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// GLTexHeap with its color plane, and what a frame decodes kept until VulkanTextures uploads it.
class VkTexelHeap : private GLTexHeap::UploadSink
{
public:
    static constexpr u32 kWidth = 1024, kRows = 4096;
    // decoded in one frame at most; larger textures are left to the shader
    static constexpr u32 kFrameTexels = GLTexHeap::DefaultBudget;

    // A rectangle of one of the heap's images; First is its first texel in Decoded::Texels.
    struct Rect
    {
        u32 X, Y, Width, Height;
        u32 First;
    };
    template <class Texel>
    struct Decoded
    {
        std::unique_ptr<Texel[]> Texels = std::make_unique<Texel[]>(kFrameTexels);
        u32 NumTexels = 0;
        std::vector<Rect> Rects;

        // Room for a rectangle's texels, null when there is none, which the budget rules out.
        Texel* Add(u32 x, u32 y, u32 width, u32 height)
        {
            if (NumTexels + width * height > kFrameTexels)
                return nullptr;
            Rects.push_back({x, y, width, height, NumTexels});
            NumTexels += width * height;
            return &Texels[Rects.back().First];
        }
    };

    VkTexelHeap();
    // Before each drawn frame's Use calls, which read both (GPU::VRAMFlat_Texture and VRAMFlat_TexPal); dirty is what changed since the last.
    void BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty);
    // The texture's VkSceneVertex::TexWord, made of the kVkTexWord bits, or 0 when the shader has to decode it itself.
    u32 Use(u32 texParam, u32 texPalette);

    // what Use decoded since BeginFrame: GLTexHeap's records as R, G, B, A, and palette words with alpha in the top bit as on the DS
    Decoded<u32> Records;
    Decoded<u16> Colors;

private:
    void Upload(u32 x, u32 y, u32 w, u32 h, const u8* data) override;
    void UploadColor(u32 x, u32 y, u32 w, u32 h, const u16* data) override;

    const u8* Texture = nullptr;
    GLTexHeap Heap;
    // the palette memory with each word rotated left, as GLTexHeap has alpha in the lowest bit
    u16 Palette[48*1024] {};
};

}

#endif
