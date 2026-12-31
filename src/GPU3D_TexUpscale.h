#ifndef GPU3D_TEXUPSCALE_H
#define GPU3D_TEXUPSCALE_H

#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "types.h"

namespace melonDS
{

// GPU::TexUpscale's values
enum
{
    TexUpscale_Off,
    TexUpscale_xBRZ,
    TexUpscale_xBRZOutlines, // cut-out edges keep the shape they have in the texture
};

constexpr u32 TexUpscaleFactor = 4;

// RGB6A5 texels at 4 times the width and height; wrap is TexParam bits 16-19, and only softAlpha allows an alpha between 0 and 31.
std::vector<u32> UpscaleTexture(const u32* texels, u32 width, u32 height, u32 wrap, bool softAlpha, int filter);

// Builds xBRZ's 64 MB color table (about 50 ms, once), so that the first texture drawn in a game doesn't wait for it.
void PrepareTexUpscale();

// Finds textures with a new picture at almost every frame (display capture, video), which cost too much to upscale each time.
class TexUpscaleGuard
{
public:
    static constexpr u32 MaxNewPictures = 4;
    static constexpr u32 SoonFrames = 8;
    static constexpr size_t MaxTextures = 1024;
    static constexpr size_t MaxRefused = 1024;

    // Notes a decode of a texture; returns whether to upscale its picture, always true for one upscaled before, or refused before in this texture.
    bool NoteDecode(u64 textureKey, u64 pictureKey, u32 frame, bool upscaledBefore);
    void Clear();

private:
    struct History
    {
        u32 Frame;
        u32 NewPictures; // in a row, each soon after the texture's decode before it
    };
    std::unordered_map<u64, History> Histories; // by texture key
    std::unordered_set<u64> Refused; // texture and picture keys combined
};

// Upscaled pictures kept by content, as animations cycle through a few, behind a TexUpscaleGuard.
class UpscaledPictures
{
public:
    using Picture = std::shared_ptr<const std::vector<u32>>;

    // The decoded texture (RGB6A5, its size and format in texParam) with a filter other than Off; null when the guard refuses it.
    Picture Get(u64 textureKey, u32 frame, u32 texParam, const u32* texels, int filter);
    void Clear();

private:
    static constexpr size_t MaxBytes = 256*1024*1024;

    std::unordered_map<u64, Picture> Pictures; // by content, size, wrap and kind of alpha
    size_t Bytes = 0;
    TexUpscaleGuard Guard;
};

}

#endif
