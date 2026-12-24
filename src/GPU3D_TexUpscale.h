#ifndef GPU3D_TEXUPSCALE_H
#define GPU3D_TEXUPSCALE_H

#include <unordered_map>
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

    // Notes a decode of the texture with this cache key; returns whether to upscale its picture, always true for a known one.
    bool NoteDecode(u64 key, u32 frame, bool known);
    void Clear() { Histories.clear(); }

private:
    struct History
    {
        u32 Frame;
        u32 NewPictures; // in a row, each soon after the texture's decode before it
    };
    std::unordered_map<u64, History> Histories;
};

}

#endif
