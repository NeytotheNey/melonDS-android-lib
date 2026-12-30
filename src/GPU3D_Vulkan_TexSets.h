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

// The frontend's hidden, light, UI and focus textures and the texture listing for the Vulkan renderer; no Vulkan calls

#ifndef GPU3D_VULKAN_TEXSETS_H
#define GPU3D_VULKAN_TEXSETS_H

#include <memory>
#include <vector>

#include "GPU3D_OpenGLTexHeap.h"
#include "GPU3D_Vulkan_Types.h"

namespace melonDS
{

// GLRenderer's sets of the same names, by content hash, and what a scene's polygons find of them.
class VkTextureSets
{
public:
    // As Renderer3D's SetHiddenTextures and so on.
    void SetHidden(const u32* hashes, u32 count);
    void SetLight(const u32* hashes, u32 count);
    void SetUi(const u32* hashes, u32 count);
    void SetFocus(const u32* hashes, u32 count);
    void SetListing(bool on);
    [[nodiscard]] const TextureList* GetList() const noexcept { return List.get(); }

    // Whether a set changed since the last BeginScene, so an unchanged scene has to be drawn too.
    [[nodiscard]] bool HasChanged() const noexcept { return Changed; }

    // Every frame, drawn or not, with what changed in the texture memory since the last call; Use reads both memories.
    void BeginFrame(const u8* texture, const u8* palette, const VkTextureDirty& dirty);
    // Whether polygons need Use, as of BeginFrame: there is a set or the listing is on.
    [[nodiscard]] bool IsActive() const noexcept { return Hashes != nullptr; }

    // Before each drawn scene, also without sets: forgets the last one's focus and list.
    void BeginScene();
    struct Marks
    {
        bool Hidden, Light, Ui;  // one at most
    };
    // Once for each of the scene's polygons but degenerate ones; texturing is DISP3DCNT bit 0. Notes the focus and lists the texture.
    Marks Use(const Polygon& polygon, bool texturing);
    // The scene's biggest polygon with a focus texture, only Found and Depth, which is its first vertex's FinalZ.
    [[nodiscard]] const DepthFocus& GetFocus() const noexcept { return SceneFocus; }

private:
    void Set(std::vector<u32>& set, const u32* hashes, u32 count);
    void NoteFocus(const Polygon& polygon);
    void ListTexture(const Polygon& polygon, u32 hash, const Marks& marks, bool focus);

    std::vector<u32> Hidden, Light, Ui, Focus;
    bool Changed = false;
    std::unique_ptr<TextureList> List;

    // made on first need, dropped when nothing needs it
    std::unique_ptr<GLTexHashes> Hashes;
    const u8* Texture = nullptr;
    const u8* Palette = nullptr;

    DepthFocus SceneFocus {};
    s64 SceneFocusArea = -1;
};

}

#endif
