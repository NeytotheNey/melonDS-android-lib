#ifndef GPU3D_TEXUPSCALE_H
#define GPU3D_TEXUPSCALE_H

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

}

#endif
