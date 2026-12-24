#include "GPU3D_TexUpscale.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "xbrz/xbrz.h"

namespace melonDS
{

namespace
{

// How many source texels the filters see past each border.
constexpr int Padding = 6;
constexpr float Pi = 3.14159265358979f;

// Premultiplied RGBA from 0 to 1, so a clear texel has no color to give.
using Color = std::array<float, 4>;

struct Image
{
    int Width, Height;
    std::vector<Color> Pixels;

    Image(int width, int height) : Width(width), Height(height), Pixels((size_t)width * height) {}

    Color& operator()(int x, int y) { return Pixels[(size_t)y * Width + x]; }
    // a read past the border gets the nearest pixel
    const Color& At(int x, int y) const
    {
        return Pixels[(size_t)std::clamp(y, 0, Height - 1) * Width + std::clamp(x, 0, Width - 1)];
    }
};

Image Premultiply(const std::vector<u32>& rgba, int width, int height)
{
    Image out(width, height);
    for (size_t i = 0; i < rgba.size(); i++)
    {
        const float alpha = (rgba[i] >> 24) / 255.f;
        for (int c = 0; c < 3; c++)
            out.Pixels[i][c] = ((rgba[i] >> (c * 8)) & 0xFF) / 255.f * alpha;
        out.Pixels[i][3] = alpha;
    }
    return out;
}

std::vector<u32> Unpremultiply(const Image& image)
{
    std::vector<u32> out(image.Pixels.size());
    for (size_t i = 0; i < out.size(); i++)
    {
        const Color& pixel = image.Pixels[i];
        const float alpha = pixel[3];
        if (alpha < 0.004f)
            continue;
        out[i] = (u32)std::lround(alpha * 255) << 24;
        for (int c = 0; c < 3; c++)
            out[i] |= (u32)std::lround(std::clamp(pixel[c] / alpha, 0.f, 1.f) * 255) << (c * 8);
    }
    return out;
}

float Difference(const Color& a, const Color& b)
{
    float sum = 0;
    for (int c = 0; c < 4; c++)
        sum += std::fabs(a[c] - b[c]);
    return sum * 255;
}

// The cubic halfway between b and c, kept between the two so that it can't ring.
Color CubicMiddle(const Color& a, const Color& b, const Color& c, const Color& d)
{
    Color out;
    for (int i = 0; i < 4; i++)
    {
        const float middle = (9 * (b[i] + c[i]) - a[i] - d[i]) / 16;
        out[i] = std::clamp(middle, std::min(b[i], c[i]), std::max(b[i], c[i]));
    }
    return out;
}

// Takes the direction with the smaller change, which runs along the edge, or a mix when the two are close.
Color AlongEdge(float change1, float change2, const Color& color1, const Color& color2)
{
    if (1 + change1 > 1.15f * (1 + change2))
        return color2;
    if (1 + change2 > 1.15f * (1 + change1))
        return color1;
    const float weight1 = 1 / (1 + change1 * change1 * change1 * change1 * change1);
    const float weight2 = 1 / (1 + change2 * change2 * change2 * change2 * change2);
    Color out;
    for (int c = 0; c < 4; c++)
        out[c] = (color1[c] * weight1 + color2[c] * weight2) / (weight1 + weight2);
    return out;
}

// The pixel between four known ones, from the cubics along the two diagonals.
Color DiagonalMiddle(const Image& in, int x, int y)
{
    float upRight = 0, downRight = 0;
    for (int j = -1; j <= 1; j++)
    {
        for (int i = -1; i <= 1; i++)
        {
            upRight += Difference(in.At(x + i + 1, y + j), in.At(x + i, y + j + 1));
            downRight += Difference(in.At(x + i, y + j), in.At(x + i + 1, y + j + 1));
        }
    }
    return AlongEdge(upRight, downRight,
        CubicMiddle(in.At(x + 2, y - 1), in.At(x + 1, y), in.At(x, y + 1), in.At(x - 1, y + 2)),
        CubicMiddle(in.At(x - 1, y - 1), in.At(x, y), in.At(x + 1, y + 1), in.At(x + 2, y + 2)));
}

// The pixel between two known ones in its row and two in its column, where x + y is odd.
Color StraightMiddle(const Image& in, int x, int y)
{
    // near the border the cubics don't fit; a mirrored neighbor is a known pixel too, and the padding is cut off later
    if (x < 3 || y < 3 || x >= in.Width - 3 || y >= in.Height - 3)
    {
        const Color &left = in.At(x > 0 ? x - 1 : 1, y), &right = in.At(x < in.Width - 1 ? x + 1 : x - 1, y);
        Color out;
        for (int c = 0; c < 4; c++)
            out[c] = (left[c] + right[c]) / 2;
        return out;
    }

    static constexpr int Pairs[5][2] = {{-2, -1}, {0, -1}, {-1, 0}, {-2, 1}, {0, 1}};
    float horizontal = 0, vertical = 0;
    for (const auto& [along, across] : Pairs)
    {
        horizontal += Difference(in.At(x + along, y + across), in.At(x + along + 2, y + across));
        vertical += Difference(in.At(x + across, y + along), in.At(x + across, y + along + 2));
    }
    return AlongEdge(horizontal, vertical,
        CubicMiddle(in.At(x - 3, y), in.At(x - 1, y), in.At(x + 1, y), in.At(x + 3, y)),
        CubicMiddle(in.At(x, y - 3), in.At(x, y - 1), in.At(x, y + 1), in.At(x, y + 3)));
}

// Directional cubic convolution interpolation (Zhou, Shen and Dong, 2012) to twice the size.
Image DoubleAlongEdges(const Image& in)
{
    Image out(in.Width * 2, in.Height * 2);
    for (int y = 0; y < in.Height; y++)
    {
        for (int x = 0; x < in.Width; x++)
        {
            out(x * 2, y * 2) = in.At(x, y);
            out(x * 2 + 1, y * 2 + 1) = DiagonalMiddle(in, x, y);
        }
    }
    for (int y = 0; y < out.Height; y++)
    {
        for (int x = 1 - (y & 1); x < out.Width; x += 2)
            out(x, y) = StraightMiddle(out, x, y);
    }
    return out;
}

// Two doublings leave the source texels at every fourth pixel; this moves them 1.5 pixels, back to the middle of their 4x4 block.
Image Center(const Image& in)
{
    Image rows(in.Width, in.Height), out(in.Width, in.Height);
    for (int y = 0; y < in.Height; y++)
    {
        for (int x = 0; x < in.Width; x++)
            rows(x, y) = CubicMiddle(in.At(x - 3, y), in.At(x - 2, y), in.At(x - 1, y), in.At(x, y));
    }
    for (int y = 0; y < in.Height; y++)
    {
        for (int x = 0; x < in.Width; x++)
            out(x, y) = CubicMiddle(rows.At(x, y - 3), rows.At(x, y - 2), rows.At(x, y - 1), rows.At(x, y));
    }
    return out;
}

// One step of mean curvature motion at a pixel: it blurs along the edge only, with one direction for all channels.
Color CurvatureStep(const Image& in, int x, int y)
{
    const Color& center = in.At(x, y);
    const Color &left = in.At(x - 1, y), &right = in.At(x + 1, y), &up = in.At(x, y - 1), &down = in.At(x, y + 1);
    const Color &upLeft = in.At(x - 1, y - 1), &upRight = in.At(x + 1, y - 1);
    const Color &downLeft = in.At(x - 1, y + 1), &downRight = in.At(x + 1, y + 1);

    // the structure tensor, summed over the channels
    float xx = 0, yy = 0, xy = 0;
    for (int c = 0; c < 4; c++)
    {
        const float gradientX = (right[c] - left[c]) / 2, gradientY = (down[c] - up[c]) / 2;
        xx += gradientX * gradientX;
        yy += gradientY * gradientY;
        xy += gradientX * gradientY;
    }
    if (xx + yy < 1e-6f)
        return center;
    const float gradientAngle = 0.5f * std::atan2(2 * xy, xx - yy);
    const float edgeX = -std::sin(gradientAngle), edgeY = std::cos(gradientAngle);

    Color out;
    for (int c = 0; c < 4; c++)
    {
        const float curveXX = right[c] + left[c] - 2 * center[c];
        const float curveYY = down[c] + up[c] - 2 * center[c];
        const float curveXY = (downRight[c] + upLeft[c] - upRight[c] - downLeft[c]) / 4;
        const float along = edgeX * edgeX * curveXX + 2 * edgeX * edgeY * curveXY + edgeY * edgeY * curveYY;
        out[c] = std::clamp(center[c] + 0.25f * along, 0.f, 1.f);
    }
    return out;
}

Image SmoothCurves(Image image)
{
    constexpr int Steps = 4;
    Image next(image.Width, image.Height);
    for (int step = 0; step < Steps; step++)
    {
        for (int y = 0; y < image.Height; y++)
        {
            for (int x = 0; x < image.Width; x++)
                next(x, y) = CurvatureStep(image, x, y);
        }
        std::swap(image, next);
    }
    return image;
}

constexpr int Sectors = 8;

struct SectorOffset
{
    int X, Y;
    std::array<float, Sectors> Weights;
};

// A disc cut into eight overlapping sectors: each pixel's Gaussian weight in each of them.
std::vector<SectorOffset> MakeSectors()
{
    constexpr int Radius = 4;
    constexpr float Sigma = Radius * 0.5f;
    std::vector<SectorOffset> disc;
    for (int y = -Radius; y <= Radius; y++)
    {
        for (int x = -Radius; x <= Radius; x++)
        {
            if (x * x + y * y > Radius * Radius + 1)
                continue;
            SectorOffset offset {x, y, {}};
            const float gauss = std::exp(-(x * x + y * y) / (2 * Sigma * Sigma));
            for (int i = 0; i < Sectors; i++)
            {
                const float distance = std::fabs(std::remainder(std::atan2((float)y, (float)x) - i * Pi / 4, 2 * Pi));
                if (x == 0 && y == 0)
                    offset.Weights[i] = gauss / Sectors;
                else if (distance < Pi / 4)
                    offset.Weights[i] = gauss * std::pow(std::cos(distance * 2), 2.f);
            }
            disc.push_back(offset);
        }
    }
    return disc;
}

// The mean of the sectors around a pixel, where a sector counts for less the more its colors differ.
Color SectorMean(const Image& in, int x, int y, const std::vector<SectorOffset>& disc)
{
    std::array<Color, Sectors> sums {}, squares {};
    std::array<float, Sectors> weights {};
    for (const SectorOffset& offset : disc)
    {
        const Color& pixel = in.At(x + offset.X, y + offset.Y);
        for (int i = 0; i < Sectors; i++)
        {
            const float weight = offset.Weights[i];
            if (weight <= 0)
                continue;
            weights[i] += weight;
            for (int c = 0; c < 4; c++)
            {
                sums[i][c] += weight * pixel[c];
                squares[i][c] += weight * pixel[c] * pixel[c];
            }
        }
    }

    Color out {};
    float total = 0;
    for (int i = 0; i < Sectors; i++)
    {
        float variance = 0;
        for (int c = 0; c < 4; c++)
        {
            sums[i][c] /= weights[i];
            variance += std::max(0.f, squares[i][c] / weights[i] - sums[i][c] * sums[i][c]);
        }
        const float deviation = std::sqrt(variance) * 255;
        const float weight = std::max(1 / (1 + std::pow(deviation * 0.25f, 8.f)), 1e-12f);
        total += weight;
        for (int c = 0; c < 4; c++)
            out[c] += weight * sums[i][c];
    }
    for (float& channel : out)
        channel /= total;
    return out;
}

// The generalized Kuwahara filter (Papari et al., 2007), which gives flat patches with sharp edges, like brush strokes.
Image Kuwahara(const Image& in)
{
    static const std::vector<SectorOffset> disc = MakeSectors();
    Image out(in.Width, in.Height);
    for (int y = 0; y < in.Height; y++)
    {
        for (int x = 0; x < in.Width; x++)
            out(x, y) = SectorMean(in, x, y, disc);
    }
    return out;
}

std::vector<u32> ScalePainted(const std::vector<u32>& rgba, int width, int height)
{
    const Image doubled = DoubleAlongEdges(Premultiply(rgba, width, height));
    return Unpremultiply(Kuwahara(SmoothCurves(Center(DoubleAlongEdges(doubled)))));
}

std::vector<u32> ScaleXBRZ(const std::vector<u32>& rgba, int width, int height)
{
    std::vector<u32> out(rgba.size() * TexUpscaleFactor * TexUpscaleFactor);
    xbrz::scale(TexUpscaleFactor, rgba.data(), out.data(), width, height, xbrz::ColorFormat::ARGB);
    return out;
}

// The texel the hardware reads at a coordinate that may lie past the border.
int WrapCoord(int coord, int size, bool repeat, bool mirror)
{
    if (!repeat)
        return std::clamp(coord, 0, size - 1);
    const int period = mirror ? size * 2 : size;
    const int wrapped = (coord % period + period) % period;
    return wrapped < size ? wrapped : period - 1 - wrapped;
}

u32 RGB6A5ToRGBA8(u32 texel)
{
    const u32 alpha = texel >> 24;
    if (alpha == 0)
        return 0;
    u32 out = (alpha * 255 + 15) / 31 << 24;
    for (int shift = 0; shift < 24; shift += 8)
        out |= (((texel >> shift) & 0x3F) * 255 + 31) / 63 << shift;
    return out;
}

u32 RGBA8ToRGB6A5(u32 pixel, bool softAlpha)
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
        out |= (((pixel >> shift) & 0xFF) * 63 + 127) / 255 << shift;
    return out;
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
            padded[(size_t)y * paddedWidth + x] = RGB6A5ToRGBA8(row[WrapCoord(x - Padding, width, wrap & 1, wrap & 4)]);
    }

    const std::vector<u32> scaled = filter == TexUpscale_Painted
        ? ScalePainted(padded, paddedWidth, paddedHeight) : ScaleXBRZ(padded, paddedWidth, paddedHeight);

    const u32 outWidth = width * TexUpscaleFactor, outHeight = height * TexUpscaleFactor;
    constexpr u32 Margin = Padding * TexUpscaleFactor;
    std::vector<u32> out((size_t)outWidth * outHeight);
    for (u32 y = 0; y < outHeight; y++)
    {
        const u32* row = &scaled[(size_t)(y + Margin) * paddedWidth * TexUpscaleFactor + Margin];
        for (u32 x = 0; x < outWidth; x++)
            out[(size_t)y * outWidth + x] = RGBA8ToRGB6A5(row[x], softAlpha);
    }
    return out;
}

}
