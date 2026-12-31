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

// VulkanRenderer's state, for its own files only (GPU3D_Vulkan.cpp and GPU3D_Vulkan_Present.cpp)

#ifndef GPU3D_VULKAN_INTERNAL_H
#define GPU3D_VULKAN_INTERNAL_H

#include <algorithm>
#include <optional>

#include "GPU3D_Adaptive.h"
#include "GPU3D_Vulkan.h"
#include "GPU3D_Vulkan_DrawList.h"
#include "GPU3D_Vulkan_Frames.h"
#include "GPU3D_Vulkan_Pipelines.h"
#include "GPU3D_Vulkan_Readback.h"
#include "GPU3D_Vulkan_Record.h"
#include "GPU3D_Vulkan_Scene.h"
#include "GPU3D_Vulkan_Targets.h"
#include "GPU3D_Vulkan_TexScan.h"
#include "GPU3D_Vulkan_TexSets.h"
#include "GPU3D_Vulkan_TexUpscale.h"
#include "GPU3D_Vulkan_Textures.h"
#include "GPU_OpenGL.h"
#include "GPU_Pace.h"
#include "VulkanDevice.h"
#include "VulkanShared.h"

namespace melonDS
{

// The time the emulator thread spent in one kind of call, for the VKPACE line.
struct VkCallTime
{
    s64 Ns = 0;
    s64 MaxNs = 0;

    [[nodiscard]] double Ms() const noexcept { return Ns / 1e6; }
    [[nodiscard]] double MaxMs() const noexcept { return MaxNs / 1e6; }
};

// Adds the time until it goes out of scope.
class VkCallTimer
{
public:
    explicit VkCallTimer(VkCallTime& time) noexcept : Time(time), StartNs(PaceFenceQueue::NowNs()) {}
    ~VkCallTimer()
    {
        const s64 ns = PaceFenceQueue::NowNs() - StartNs;
        Time.Ns += ns;
        Time.MaxNs = std::max(Time.MaxNs, ns);
    }
    VkCallTimer(const VkCallTimer&) = delete;
    VkCallTimer& operator=(const VkCallTimer&) = delete;

private:
    VkCallTime& Time;
    const s64 StartNs;
};

// What a Blit shows: a render's color image, with its depth while the frontend wants depth.
struct VkPicture
{
    std::unique_ptr<VulkanSharedImage> Color;
    std::unique_ptr<VulkanSharedImage> Depth;
    // the last render into Color also resolved its depth, and the camera it was drawn with
    bool HasDepth = false;
    DepthCamera Camera {};
};

// Destroyed from the bottom up, so each part goes before what it was made from.
struct VulkanRenderer::State
{
    ~State();

    std::optional<GLCompositor> Compositor {GLCompositor::New()};
    std::unique_ptr<VulkanDevice> Device;
    std::unique_ptr<VulkanSharing> Sharing;
    VkPicture Pictures[kVkFrames];
    // the picture from before a resize that failed, else empty
    VkPicture LastPicture;
    VulkanPipelines Pipelines;
    VulkanTextures Textures;
    VulkanFrames Frames;
    VulkanReadback Readback;
    VulkanTargets Targets;
    std::unique_ptr<VkTextureScan> TextureScan = std::make_unique<VkTextureScan>();
    std::unique_ptr<VkTexelHeap> TexelHeap = std::make_unique<VkTexelHeap>();
    // only while UpscaleFilter is on and its memory could be made
    std::unique_ptr<VkUpscaledTextures> Upscaled;
    std::unique_ptr<VkTextureSets> TextureSets = std::make_unique<VkTextureSets>();
    std::unique_ptr<VkScene> Scene = std::make_unique<VkScene>();
    std::unique_ptr<VkDrawList> Draws = std::make_unique<VkDrawList>();

    // what a Blit shows: the picture submitted last, null before the first targets
    VkPicture* Shown = nullptr;
    // from KeepFrameForBlit to the Blit after the render: Shown before it, which stays whole as the render draws the other one; else null
    VkPicture* Kept = nullptr;
    // the compositor bound the picture's color, and its depth, in this Blit
    bool Bound = false;
    bool DepthBound = false;
    // OutputLayout::DepthPending of the last Blit
    bool DepthPending = false;

    // the frontend has a depth texture for the next frames (SetOutputDepthTexture)
    bool DepthWanted = false;
    // a part of the depth couldn't be made, so the frontend gets none, as with GLRenderer::DepthResolveFailed
    bool DepthFailed = false;
    // the renders with depth, for DepthFocus::Scene
    u32 DepthScenes = 0;

    // the smaller of Vulkan's and OpenGL's limits, as the compositor's output has to fit too
    int MaxTargetWidth = 0;
    int MaxTargetHeight = 0;

    // 0 before the first SetRenderSettings
    int ScaleFactor = 0;
    // VulkanSharing::BlitTexel at ScaleFactor
    VkOffset2D CaptureTexel {};
    // the scale the next render sizes the targets for
    int RequestedScale = 0;
    int RequestedViewWidth = 256;
    int RequestedViewMargin = 0;
    int RequestedViewShiftX = 0, RequestedViewShiftY = 0;
    int ViewWidth = 256;
    int ViewMargin = 0;
    int ViewShiftX = 0, ViewShiftY = 0;
    WideMelon::ViewPlace Target;
    // the view of the polygons RenderFrame saw last
    WideMelon::ViewPlace DrawnView;
    // GPU::OutputCap: what SetOutputNeed last worked out
    int OutputNeed = 0;
    bool OutputAnyRatio = false;

    // the renders that still get a readback, as a capture read one lately
    int CaptureRenders = 0;

    // new targets, polygons of another view or a reset, so an unchanged scene is drawn too
    bool TargetsChanged = true;
    bool TexMemDirtyAll = true;
    // GPU::TexUpscale as far as the scale allows it, and that it changed since the last drawn render
    int UpscaleFilter = TexUpscale_Off;
    bool UpscaleChanged = false;
    int SeamsDrawn = 0;
    // the frontend's sun shadows and the last drawn ones, as new ones need an unchanged scene drawn again
    SunShadows Sun;
    SunShadows SunDrawn;

    // GPU::Adaptive3D: which changed scenes are drawn
    AdaptiveCadence Cadence;
    // the last render was left out, so the picture is older than the scene and the next render is drawn even if identical
    bool AdaptiveStale = false;
    // set around RedrawSkippedFrame's render
    bool AdaptiveRedraw = false;
    // line 0 found a capture of the 3D since the last render at line 215
    bool CapturedSinceRender = false;
    s64 AdaptiveRenderNs = 0;
    // the texture memory changes of the renders left out since the last drawn one
    VkTextureDirty SkippedDirty;

    // GPU::GLPace: as GLRenderer's, a fence per unfinished Blit
    PaceFenceQueue PaceFences {500000000, GL_SYNC_FLUSH_COMMANDS_BIT};
    struct
    {
        s64 StartNs = 0;
        u32 Blits = 0, Renders = 0, Same = 0;
        u32 Waits = 0, Timeouts = 0, Stale = 0;
        int MaxPending = 0;
        VkCallTime Pace;      // WaitForPace
        VkCallTime Begin;     // the fence of the render before the last
        VkCallTime GLDone;    // BeforeSubmit, which on the desktop waits for GL
        VkCallTime Submit;    // the submit and AfterSubmit
        VkCallTime Handoff;   // BindForGL and EndGLUse
        VkCallTime Readback;  // GetLine(0)
    } Log;

    [[nodiscard]] bool TargetFits(int width, int scale) const noexcept;
    [[nodiscard]] bool MarginFits(int margin, int scale) const noexcept;
    [[nodiscard]] bool ScaleFits(int scale) const noexcept;
    [[nodiscard]] int FitScale(int scale) const noexcept;
    int ResolveViewWidth(int width, int scale) noexcept;
    [[nodiscard]] int ResolveViewMargin(int margin, int width, int scale) const noexcept;
    void ResolveViewShift() noexcept;
    WideMelon::ViewPlace FrameTarget(const GPU& gpu) noexcept;
    [[nodiscard]] VkPicture* BlitPicture() const noexcept { return Kept ? Kept : Shown; }

    // These return false after a failure.
    bool ResizeTargets(int scale, const WideMelon::ViewPlace& target);
    bool MakeTargets(int width, int height);
    bool ClearPicture();
    bool UpdateDepthOut(bool canMake);
    bool FreeDepthOut();
    bool SubmitFrame(VkFrame& frame, VkPicture& picture);
    bool UpdateUpscale(const GPU& gpu);
    bool DrawFrame(const GPU& gpu, const VkTextureDirty& dirty);

    void SyncTextureMemory(GPU& gpu, VkTextureDirty& dirty);
    bool NeedsDraw(const GPU& gpu, const VkTextureDirty& dirty) noexcept;
    bool KeepsCadence(const GPU& gpu, bool changed, u32 drawWhy) noexcept;
    [[nodiscard]] VkSceneInput SceneInput(const GPU& gpu) const noexcept;
    [[nodiscard]] bool NeedsDepthOut() const noexcept { return DepthWanted && !DepthFailed; }
    // the depth images are there, some frames after the frontend first wants depth
    [[nodiscard]] bool HasDepthOut() const noexcept { return Pictures[0].Depth != nullptr; }
    bool MakeDepthOut();
    DepthCamera SceneDepthCamera(const GPU3D& gpu3d) noexcept;

    void ResetCompositor() noexcept;
    void ResetAdaptive() noexcept;
    void UpdatePace(const GPU& gpu) noexcept;
    void WaitForPace() noexcept;
    void LogPace(const GPU& gpu) noexcept;
};

}

#endif
