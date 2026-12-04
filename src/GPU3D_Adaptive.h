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

// GPU::Adaptive3DCount: what adaptive 3D did at line 215 since the frontend last zeroed it.
// Renders were drawn, Skipped left out by the cadence, Flushes are the renders of a left-out scene
// drawn because the scene stopped changing (also in Renders), and Refused are the renders the
// cadence would have left out but the renderer's guards wouldn't let it (also in Renders). Late
// counts the frames whose pacing check (GPU::GLPace, GPU::ComputePace) found an earlier frame's
// fence unfinished, a sign the GPU is behind; with pacing off it stays 0

// the guards that refused a render, as indices into Adaptive3DStats::Why and bits (1u << index) in
// the renderers' masks. Line: not line 215, or a redraw. Targets, Seams, NeedsDepth, Sun: the GL
// renderer's new targets, seams, missing depth and sun shadows. Textures: new hidden, light, UI or
// focus textures. DepthWanted: the frontend wants depth. Keep: a color buffer kept for the Blit.
// Captured: this frame captured. CaptureArmed: the next capture is armed. HalfCam: HalfCamera isn't
// idle. Old: the last render is half a second old. Force: the compute renderer's ForceRender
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

// GPU::Adaptive3D: draws one of every N scenes that changed and keeps the last 3D image up for the
// others. it counts changed scenes rather than frames, so the spacing stays even: a game that swaps
// every frame shows its 3D at 30 Hz with N = 2, one that swaps every other frame at 15 Hz.
// shared by the OpenGL and compute renderers, and free of GL and GPU types so it can be tested on
// its own. the renderer asks Decide once per RenderFrame call at line 215 that isn't a redraw and
// gets past its identical-frame skip, and tells it about the ones that don't (NoteIdentical)
class AdaptiveCadence
{
public:
    static constexpr int MaxDivisor = 3;

    // a line-215 frame the renderer skipped as identical to the image, with nothing left out before
    // it. it only moves the count of frames since the scene last changed
    void NoteIdentical() noexcept
    {
        FramesSinceChange = std::min(FramesSinceChange + 1, MaxGap);
        Undoable = false;
    }

    // whether this line-215 frame is drawn. changed: the frame would be drawn for any reason but a
    // left-out scene. stale: an earlier scene was left out, so the image is older than the scene.
    // canSkip: the renderer's guards let it leave the frame out. divisor is GPU::Adaptive3D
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

    // the compute renderer's backlog pacing left out the render Decide just said to draw. the
    // scenes counted since the last draw stand, so the next changed scene is drawn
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

    // a reset or a savestate load: what was counted belongs to the old scenes, and the next scene
    // that changes is drawn, as the image on screen can't stand for it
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
