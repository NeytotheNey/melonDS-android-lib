#include "GPU3D_TexUpscale.h"

#include <algorithm>

#include "GPU3D.h"
#include "xbrz/xbrz.h"

#define XXH_STATIC_LINKING_ONLY
#include "xxhash/xxhash.h"

namespace melonDS
{

namespace
{

// xBRZ blends a texel's four corners, and each corner's 4x4 kernel reaches 2 texels away.
constexpr int Padding = 2;

// The texel the hardware reads at a coordinate that may lie past the border.
int WrapCoord(int coord, int size, bool repeat, bool mirror)
{
    if (!repeat)
        return std::clamp(coord, 0, size - 1);
    const int period = mirror ? size * 2 : size;
    const int wrapped = (coord % period + period) % period;
    return wrapped < size ? wrapped : period - 1 - wrapped;
}

// xBRZ's ARGB has blue in the low byte, where our texels have red, and it weighs the two differently.
u32 RGB6A5ToARGB8(u32 texel)
{
    const u32 alpha = texel >> 24;
    if (alpha == 0)
        return 0;
    u32 out = (alpha * 255 + 15) / 31 << 24;
    for (int shift = 0; shift < 24; shift += 8)
        out |= (((texel >> shift) & 0x3F) * 255 + 31) / 63 << (16 - shift);
    return out;
}

u32 ARGB8ToRGB6A5(u32 pixel, bool softAlpha)
{
    u32 alpha = pixel >> 24;
    if (softAlpha)
        alpha = (alpha * 31 + 127) / 255;
    else
        alpha = alpha >= 128 ? 31 : 0;
    if (alpha == 0)
        return 0;
    u32 out = alpha << 24;
    for (int shift = 0; shift < 24; shift += 8)
        out |= (((pixel >> (16 - shift)) & 0xFF) * 63 + 127) / 255 << shift;
    return out;
}

// The pixel's color with its source texel's alpha; a nearly clear pixel has no color to use, so it takes the texel's.
u32 WithTexelAlpha(u32 pixel, u32 texel)
{
    const u32 color = pixel >> 24 >= 8 ? pixel : texel;
    return (color & 0xFFFFFF) | (texel & 0xFF000000);
}

}

std::vector<u32> UpscaleTexture(const u32* texels, u32 width, u32 height, u32 wrap, bool softAlpha, int filter)
{
    const int paddedWidth = width + Padding * 2, paddedHeight = height + Padding * 2;
    std::vector<u32> padded((size_t)paddedWidth * paddedHeight);
    for (int y = 0; y < paddedHeight; y++)
    {
        const u32* row = &texels[WrapCoord(y - Padding, height, wrap & 2, wrap & 8) * width];
        for (int x = 0; x < paddedWidth; x++)
            padded[(size_t)y * paddedWidth + x] = RGB6A5ToARGB8(row[WrapCoord(x - Padding, width, wrap & 1, wrap & 4)]);
    }

    std::vector<u32> scaled(padded.size() * TexUpscaleFactor * TexUpscaleFactor);
    xbrz::scale(TexUpscaleFactor, padded.data(), scaled.data(), paddedWidth, paddedHeight, xbrz::ColorFormat::ARGB);

    const bool keepOutlines = filter == TexUpscale_xBRZOutlines && !softAlpha;
    const u32 outWidth = width * TexUpscaleFactor, outHeight = height * TexUpscaleFactor;
    std::vector<u32> out((size_t)outWidth * outHeight);
    for (u32 y = 0; y < outHeight; y++)
    {
        const u32* sourceRow = &padded[(size_t)(y / TexUpscaleFactor + Padding) * paddedWidth + Padding];
        const u32* row = &scaled[((size_t)(y + Padding * TexUpscaleFactor) * paddedWidth + Padding) * TexUpscaleFactor];
        for (u32 x = 0; x < outWidth; x++)
        {
            const u32 pixel = keepOutlines ? WithTexelAlpha(row[x], sourceRow[x / TexUpscaleFactor]) : row[x];
            out[(size_t)y * outWidth + x] = ARGB8ToRGB6A5(pixel, softAlpha);
        }
    }
    return out;
}

void PrepareTexUpscale()
{
    // xBRZ makes the table at its first color comparison, which four texels that all differ bring about
    const u32 pixels[4] = {0xFF000000, 0xFFFF0000, 0xFF00FF00, 0xFF0000FF};
    u32 scaled[4 * TexUpscaleFactor * TexUpscaleFactor];
    xbrz::scale(TexUpscaleFactor, pixels, scaled, 2, 2, xbrz::ColorFormat::ARGB);
}

bool TexUpscaleGuard::NoteDecode(u64 textureKey, u64 pictureKey, u32 frame, bool upscaledBefore)
{
    auto it = Histories.find(textureKey);
    if (it == Histories.end())
    {
        // dropping the counts only lets a texture have a few more pictures upscaled
        if (Histories.size() >= MaxTextures)
            Histories.clear();
        it = Histories.emplace(textureKey, History{frame, 0}).first;
    }

    // a refused picture that comes back in its texture is part of a loop; a video can show each picture in two textures
    const u64 refusedKey = pictureKey ^ textureKey * 0x9E3779B97F4A7C15;
    const bool repeat = upscaledBefore || Refused.erase(refusedKey) > 0;
    History& history = it->second;
    if (repeat || frame - history.Frame > SoonFrames)
        history.NewPictures = 0;
    history.Frame = frame;
    if (repeat)
        return true;
    if (history.NewPictures >= MaxNewPictures)
    {
        if (Refused.size() >= MaxRefused)
            Refused.clear();
        Refused.insert(refusedKey);
        return false;
    }
    history.NewPictures++;
    return true;
}

void TexUpscaleGuard::Clear()
{
    Histories.clear();
    Refused.clear();
}

UpscaledPictures::Picture UpscaledPictures::Get(u64 textureKey, u32 frame, u32 texParam, const u32* texels, int filter)
{
    const u32 width = TextureWidth(texParam), height = TextureHeight(texParam);
    const u32 fmt = TextureFormat(texParam);
    const bool softAlpha = fmt == 1 || fmt == 6;
    const u32 wrapAndSize = (texParam >> 16) & 0x3FF;
    const u64 pictureKey = XXH64(texels, width*height*4, wrapAndSize | (softAlpha << 10));

    auto it = Pictures.find(pictureKey);
    const bool upscaledBefore = it != Pictures.end();
    if (!Guard.NoteDecode(textureKey, pictureKey, frame, upscaledBefore))
        return nullptr;
    if (upscaledBefore)
        return it->second;

    auto picture = std::make_shared<const std::vector<u32>>(UpscaleTexture(texels, width, height, wrapAndSize & 0xF, softAlpha, filter));
    const size_t bytes = picture->size() * sizeof(u32);
    if (Bytes + bytes > MaxBytes)
    {
        Pictures.clear();
        Bytes = 0;
    }
    Bytes += bytes;
    Pictures.emplace(pictureKey, picture);
    return picture;
}

void UpscaledPictures::Clear()
{
    Pictures.clear();
    Bytes = 0;
    Guard.Clear();
}

}
