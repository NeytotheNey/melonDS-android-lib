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

#ifndef GPU3D_ADAPTIVE_H
#define GPU3D_ADAPTIVE_H

#include <algorithm>

#include "types.h"

namespace melonDS
{

// Adaptive 3D counts since the frontend last zeroed them: Renders, Skipped, Flushes, Refused, Late.

// Guards that refused a render, as indices into Adaptive3DStats::Why and bits in the renderers' masks.
enum
{
    AdaptiveWhy_Line, AdaptiveWhy_Targets, AdaptiveWhy_Seams, AdaptiveWhy_NeedsDepth, AdaptiveWhy_Sun,
    AdaptiveWhy_Textures, AdaptiveWhy_DepthWanted, AdaptiveWhy_Keep, AdaptiveWhy_Captured,
    AdaptiveWhy_CaptureArmed, AdaptiveWhy_HalfCam, AdaptiveWhy_Old, AdaptiveWhy_Force, AdaptiveWhy_Count
};

struct Adaptive3DStats
{
    u32 Renders = 0, Skipped = 0, Flushes = 0, Refused = 0, Late = 0;
    // how often each guard was among those that refused a render (AdaptiveWhy_*)
    u32 Why[AdaptiveWhy_Count] = {};

    // adds one refusal's guards, a mask of (1u << AdaptiveWhy_*) bits
    void CountWhy(u32 mask) noexcept
    {
        for (int i = 0; i < AdaptiveWhy_Count; i++)
            Why[i] += (mask >> i) & 1;
    }
};

// The guards both renderers share, as AdaptiveWhy_* bits; each renderer adds its own, and only a mask of 0 lets a render be left out.
inline u32 AdaptiveSharedWhy(int vcount, bool redraw, bool keep, bool captured, u32 captureCnt, bool halfCamIdle, s64 renderAgeNs) noexcept
{
    // DISPCAPCNT: a capture is on and its source is not B alone, so it can read the 3D
    bool captureArmed = (captureCnt & (1u << 31)) && ((captureCnt >> 29) & 0x3) != 1;
    u32 why = 0;
    if (vcount != 215 || redraw)
        why |= 1u << AdaptiveWhy_Line;
    if (keep)
        why |= 1u << AdaptiveWhy_Keep;
    if (captured)
        why |= 1u << AdaptiveWhy_Captured;
    if (captureArmed)
        why |= 1u << AdaptiveWhy_CaptureArmed;
    if (!halfCamIdle)
        why |= 1u << AdaptiveWhy_HalfCam;
    if (renderAgeNs >= 500000000)
        why |= 1u << AdaptiveWhy_Old;
    return why;
}

// GPU::Adaptive3D draws one of every N changed scenes and keeps the last 3D image up for the rest.
class AdaptiveCadence
{
public:
    static constexpr int MaxDivisor = 3;

    // A line-215 frame the renderer skipped as identical; it only moves the unchanged-frames count.
    void NoteIdentical() noexcept
    {
        FramesSinceChange = std::min(FramesSinceChange + 1, MaxGap);
        Undoable = false;
    }

    // Whether this line-215 frame is drawn; changed, stale and canSkip are the renderer's inputs.
    bool Decide(int divisor, bool changed, bool stale, bool canSkip, Adaptive3DStats& stats) noexcept
    {
        divisor = std::clamp(divisor, 1, MaxDivisor);
        FramesSinceChange = std::min(FramesSinceChange + 1, MaxGap);
        if (changed)
        {
            // the frames between the last two changed ones, which is how often the game swaps
            LastGap = std::max(FramesSinceChange, 1);
            FramesSinceChange = 0;
        }

        bool draw = true;
        bool flush = false;
        if (divisor > 1 && changed)
        {
            ScenesSinceDraw = std::min(ScenesSinceDraw + 1, MaxDivisor);
            draw = ScenesSinceDraw >= divisor;
        }
        else if (divisor > 1 && stale)
        {
            // the game missed its usual swap, so the scene left out may be the last one for a while
            flush = FramesSinceChange >= LastGap;
            draw = flush;
        }

        Undoable = false;
        bool refused = false;
        if (!draw)
        {
            if (canSkip)
            {
                stats.Skipped++;
                return false;
            }
            refused = true;
            stats.Refused++;
        }

        UndoScenes = ScenesSinceDraw;
        UndoRefused = refused;
        UndoFlush = flush;
        Undoable = true;
        ScenesSinceDraw = 0;
        stats.Renders++;
        stats.Flushes += flush;
        return true;
    }

    // Compute's backlog pacing left out a render Decide said to draw; the next changed scene is drawn.
    void UndoDraw(Adaptive3DStats& stats) noexcept
    {
        if (!Undoable)
            return;
        Undoable = false;
        ScenesSinceDraw = UndoScenes;
        stats.Renders--;
        stats.Flushes -= UndoFlush;
        stats.Refused -= UndoRefused;
    }

    // Reset or savestate load: the counted scenes are old, so the next changed scene is drawn.
    void Reset() noexcept
    {
        FramesSinceChange = 0;
        LastGap = 1;
        ScenesSinceDraw = MaxDivisor - 1;
        Undoable = false;
    }

private:
    static constexpr int MaxGap = 4;

    int FramesSinceChange = 0;
    int LastGap = 1;
    // starts one short of the largest divisor, so the first changed scene is drawn whatever it is
    int ScenesSinceDraw = MaxDivisor - 1;
    // what the last Decide that drew changed, for UndoDraw
    bool Undoable = false;
    int UndoScenes = 0;
    bool UndoFlush = false;
    bool UndoRefused = false;
};

}

#endif
