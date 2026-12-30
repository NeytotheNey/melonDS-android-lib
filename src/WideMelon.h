// WideMelon widescreen helpers.
// Copyright (C) 2026 WideMelon contributors
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <cstdint>

namespace WideMelon
{

constexpr int NativeWidth = 256;
constexpr int MaxWidth = 768;
constexpr int NativeHeight = 192;
// the vertical margin: extra 3D rows above and below the top screen's 192 (camera stage 2)
constexpr int MaxMargin = 128;

// Anything outside 256..768 or odd falls back to the native width.
inline int SanitizeWidth(int width)
{
    if (width < NativeWidth || width > MaxWidth || (width & 1))
        return NativeWidth;
    return width;
}

// n / d rounded to nearest, symmetrically around 0, kept within int32 (a shifted view's terms can add up past it)
inline int32_t RoundedRatio(int64_t n, int d)
{
    int64_t q = (n + (n < 0 ? -(d / 2) : (d / 2))) / d;
    return (int32_t)(q < INT32_MIN ? INT32_MIN : q > INT32_MAX ? INT32_MAX : q);
}

// Squeezes clip-space X so the native frustum covers 256 of the screen's [width] columns, offset (width - 256) / 2 + shiftX.
inline int32_t ProjectX(int32_t x, int32_t w, int width, int shiftX)
{
    return RoundedRatio((int64_t)x * NativeWidth + (int64_t)2 * shiftX * w, width);
}

// the margin only applies to a wide view, and is clamped to 0..MaxMargin
inline int SanitizeMargin(int margin, int viewWidth)
{
    if (viewWidth == NativeWidth || margin < 0)
        return 0;
    return margin > MaxMargin ? MaxMargin : margin;
}

// ProjectX for clip-space Y: squeezes the native frustum into 192 rows of a view [height] rows tall, margin + shiftY rows down.
inline int32_t ProjectY(int32_t y, int32_t w, int height, int shiftY)
{
    return RoundedRatio((int64_t)y * NativeHeight - (int64_t)2 * shiftY * w, height);
}

// The view shift that fits a view, so each side keeps 0 or more columns and rows.
inline int ClampShift(int shift, int room)
{
    return shift < -room ? -room : shift > room ? room : shift;
}

// A view's size and place: its width, margin and shift (as GLRenderer::SetViewWidth, SetViewMargin and SetViewShift).
struct ViewPlace
{
    int Width = NativeWidth;
    int Margin = 0;
    int ShiftX = 0;
    int ShiftY = 0;
    bool operator==(const ViewPlace& other) const noexcept
    {
        return Width == other.Width && Margin == other.Margin && ShiftX == other.ShiftX && ShiftY == other.ShiftY;
    }
    bool operator!=(const ViewPlace& other) const noexcept { return !(*this == other); }
};

// The targets for polygons built for [drawn] while [asked] is the view for new ones: as big as the bigger of the two, and at [asked]'s
// place as far as they hold all of [drawn]. So a view that only moves keeps their size, and they move once its polygons are drawn.
inline ViewPlace TargetFor(const ViewPlace& asked, const ViewPlace& drawn)
{
    // half of what each has besides the native screen, and the shift within the target's
    auto shiftFor = [](int half, int askedShift, int drawnHalf, int drawnShift)
    {
        const int room = half - drawnHalf;
        return std::clamp(askedShift, drawnShift - room, drawnShift + room);
    };
    ViewPlace target {std::max(asked.Width, drawn.Width), std::max(asked.Margin, drawn.Margin), 0, 0};
    target.ShiftX = shiftFor((target.Width - NativeWidth) / 2, asked.ShiftX, (drawn.Width - NativeWidth) / 2, drawn.ShiftX);
    target.ShiftY = shiftFor(target.Margin, asked.ShiftY, drawn.Margin, drawn.ShiftY);
    return target;
}

}
