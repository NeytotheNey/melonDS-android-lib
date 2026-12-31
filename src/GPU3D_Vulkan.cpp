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

// VulkanRenderer's setup, target sizes and the order of a frame

#include "GPU3D_Vulkan_Internal.h"

#include "GPU.h"
#include "NDS.h"
#include "Platform.h"
#include "WideMelon.h"

namespace melonDS
{

// Set by the frontend before New, never at the same time; only New reads it.
static std::string PipelineCachePath;

VulkanRenderer::VulkanRenderer(std::unique_ptr<State>&& state) noexcept : Renderer3D(true), S(std::move(state)) {}

VulkanRenderer::~VulkanRenderer() = default;

VulkanRenderer::State::~State()
{
    // Before anything is destroyed; after a timeout each part leaves its Vulkan objects alone.
    (void)Frames.WaitAll();
    PaceFences.Drop();
}

std::unique_ptr<VulkanRenderer> VulkanRenderer::New(bool highPriority) noexcept
{
    VulkanDeviceOptions options;
    options.HighPriority = highPriority;
#if defined(MELONADE_DEBUG_TOOLS) || !defined(NDEBUG)
    // Android's debug builds and the desktop's; only where the layer is installed
    options.Validation = true;
#endif
    // The device first, so that failing here has made no GL objects.
    std::unique_ptr<VulkanDevice> device = VulkanDevice::New(options);
    if (!device)
        return nullptr;

    auto state = std::make_unique<State>();
    state->Device = std::move(device);
    if (!state->Compositor)
        return nullptr;
    state->Sharing = VulkanSharing::New(*state->Device);
    if (!state->Sharing
        || !state->Pipelines.Create(*state->Device, PipelineCachePath)
        || !state->Textures.Create(*state->Device)
        || !state->Frames.Create(*state->Device, state->Pipelines, state->Textures)
        || !state->Readback.Create(*state->Device))
        return nullptr;

    GLint maxTextureSize = 0;
    GLint maxViewportDims[2] = {};
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, maxViewportDims);
    state->MaxTargetWidth = std::min({maxTextureSize, maxViewportDims[0], (GLint)state->Device->Caps.MaxWidth});
    state->MaxTargetHeight = std::min({maxTextureSize, maxViewportDims[1], (GLint)state->Device->Caps.MaxHeight});
    return std::unique_ptr<VulkanRenderer>(new VulkanRenderer(std::move(state)));
}

bool VulkanRenderer::IsSupported() noexcept
{
    return VulkanDevice::IsSupported();
}

u64 VulkanRenderer::GetGpuMemoryBytes() noexcept
{
    return VulkanDevice::GetAllocatedBytes();
}

void VulkanRenderer::SetPipelineCachePath(const std::string& path)
{
    PipelineCachePath = path;
}

bool VulkanRenderer::HasFailed() const noexcept
{
    return S->Device->HasFailed();
}

const char* VulkanRenderer::GetFailure() const noexcept
{
    return S->Device->GetErrorPlace();
}

// The next four as GLRenderer's of the same names; an unread limit counts as none.
bool VulkanRenderer::State::TargetFits(int width, int scale) const noexcept
{
    return width == WideMelon::NativeWidth || MaxTargetWidth <= 0 || width * scale <= MaxTargetWidth;
}

bool VulkanRenderer::State::MarginFits(int margin, int scale) const noexcept
{
    return margin == 0 || MaxTargetHeight <= 0 || (384 + 2 + 2 * margin) * scale <= MaxTargetHeight;
}

bool VulkanRenderer::State::ScaleFits(int scale) const noexcept
{
    return (MaxTargetWidth <= 0 || WideMelon::NativeWidth * scale <= MaxTargetWidth) &&
           (MaxTargetHeight <= 0 || (384 + 2) * scale <= MaxTargetHeight);
}

int VulkanRenderer::State::FitScale(int scale) const noexcept
{
    int fit = std::max(scale, 1);
    while (fit > 1 && !ScaleFits(fit))
        fit--;
    if (fit < scale)
        Platform::Log(Platform::LogLevel::Warn, "Vulkan renderer: %dx doesn't fit the GPU's %dx%d texture and viewport limit, using %dx\n",
            scale, MaxTargetWidth, MaxTargetHeight, fit);
    return fit;
}

int VulkanRenderer::State::ResolveViewWidth(int width, int scale) noexcept
{
    const bool fits = TargetFits(width, scale);
    if (!fits)
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: %dx%d does not fit in %d, using native width\n",
            width, scale, MaxTargetWidth);
    return ResolveWideViewWidth(width, fits, *Compositor);
}

int VulkanRenderer::State::ResolveViewMargin(int margin, int width, int scale) const noexcept
{
    margin = WideMelon::SanitizeMargin(margin, width);
    if (!MarginFits(margin, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: a margin of %d at %dx does not fit in %d rows, using none\n",
            margin, scale, MaxTargetHeight);
        return 0;
    }
    return margin;
}

void VulkanRenderer::SetViewWidth(int width) noexcept
{
    S->RequestedViewWidth = WideMelon::SanitizeWidth(width);

    // The scale decides whether it fits; otherwise the first SetRenderSettings resolves it, margin with the width.
    if (S->RequestedScale > 0)
    {
        S->ViewWidth = S->ResolveViewWidth(S->RequestedViewWidth, S->RequestedScale);
        S->ViewMargin = S->ResolveViewMargin(S->RequestedViewMargin, S->ViewWidth, S->RequestedScale);
        S->ResolveViewShift();
    }
}

void VulkanRenderer::SetViewMargin(int margin) noexcept
{
    S->RequestedViewMargin = std::clamp(margin, 0, WideMelon::MaxMargin);
    if (S->RequestedScale > 0)
    {
        S->ViewMargin = S->ResolveViewMargin(S->RequestedViewMargin, S->ViewWidth, S->RequestedScale);
        S->ResolveViewShift();
    }
}

void VulkanRenderer::SetViewShift(int x, int y) noexcept
{
    S->RequestedViewShiftX = std::clamp(x, -WideMelon::MaxWidth, WideMelon::MaxWidth);
    S->RequestedViewShiftY = std::clamp(y, -WideMelon::MaxMargin, WideMelon::MaxMargin);
    S->ResolveViewShift();
}

// As GLRenderer's: the shift new geometry gets, within the view's columns and rows on each side.
void VulkanRenderer::State::ResolveViewShift() noexcept
{
    ViewShiftX = WideMelon::ClampShift(RequestedViewShiftX, (ViewWidth - WideMelon::NativeWidth) / 2);
    ViewShiftY = WideMelon::ClampShift(RequestedViewShiftY, ViewMargin);
}

int VulkanRenderer::GetViewWidth() const noexcept
{
    return S->ViewWidth;
}

int VulkanRenderer::GetOutputWidth() const noexcept
{
    return S->Target.Width;
}

int VulkanRenderer::GetViewMargin() const noexcept
{
    return S->ViewMargin;
}

int VulkanRenderer::GetOutputMargin() const noexcept
{
    return S->Target.Margin;
}

int VulkanRenderer::GetViewShiftX() const noexcept
{
    return S->ViewShiftX;
}

int VulkanRenderer::GetViewShiftY() const noexcept
{
    return S->ViewShiftY;
}

int VulkanRenderer::GetOutputShiftX() const noexcept
{
    return S->Target.ShiftX;
}

int VulkanRenderer::GetOutputShiftY() const noexcept
{
    return S->Target.ShiftY;
}

bool VulkanRenderer::FitsWidestView() const noexcept
{
    return S->TargetFits(WideMelon::MaxWidth, S->RequestedScale) && S->MarginFits(WideMelon::MaxMargin, S->RequestedScale);
}

int VulkanRenderer::GetScaleFactor() const noexcept
{
    return S->ScaleFactor;
}

int VulkanRenderer::GetOutputScale() const noexcept
{
    return S->Compositor->GetScaleFactor();
}

void VulkanRenderer::SetRenderSettings(int scale) noexcept
{
    scale = S->FitScale(scale);
    S->RequestedScale = scale;
    S->ViewWidth = S->ResolveViewWidth(S->RequestedViewWidth, scale);
    S->ViewMargin = S->ResolveViewMargin(S->RequestedViewMargin, S->ViewWidth, scale);
    S->ResolveViewShift();

    // Later ones wait for the next render, so the Blit before it still has a picture, which the frontend sizes its frame by.
    if (S->ScaleFactor > 0)
        return;
    // The frontend finds a failure through HasFailed.
    (void)S->ResizeTargets(scale, {S->ViewWidth, S->ViewMargin, S->ViewShiftX, S->ViewShiftY});
}

// GPU::OutputCap: the targets stay as they are, only the compositor's output follows the need
void VulkanRenderer::SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept
{
    // first, so a cap that starts here builds GPU::OutputCap3D's programs (and the capture pass's) along with the exact one
    S->Compositor->SetOutputCap3D(gpu);

    const int need = S->Compositor->OutputNeed(gpu, frontendNeed);
    const bool anyRatio = S->Compositor->OutputAnyRatio(gpu);
    if (need != S->OutputNeed || anyRatio != S->OutputAnyRatio)
    {
        S->OutputNeed = need;
        S->OutputAnyRatio = anyRatio;
        // before the targets' first setup, that one caps it
        if (S->ScaleFactor > 0)
            S->Compositor->SetRenderSettings(GLCompositor::CappedScale(S->ScaleFactor, need, anyRatio), S->ScaleFactor,
                                             S->Target.Width, S->Target.Margin, S->Target.ShiftX, S->Target.ShiftY);
    }

    // debug: a line when the cap's outcome or its reason changes
    S->Compositor->LogOutputCap(gpu, frontendNeed);
}

// As GLRenderer's: the view RenderFrame draws into (WideMelon::TargetFor); shrinks only after new geometry.
WideMelon::ViewPlace VulkanRenderer::State::FrameTarget(const GPU& gpu) noexcept
{
    const WideMelon::ViewPlace asked {ViewWidth, gpu.WideY ? ViewMargin : 0, ViewShiftX, gpu.WideY ? ViewShiftY : 0};
    WideMelon::ViewPlace target = WideMelon::TargetFor(asked, gpu.GPU3D.RenderView());
    if (!TargetFits(target.Width, RequestedScale) || (target.Width != WideMelon::NativeWidth && !Compositor->PrepareWide()))
    {
        target.Width = ViewWidth;
        target.ShiftX = ViewShiftX;
    }
    if (target.Width == WideMelon::NativeWidth)
        return {};
    if (!MarginFits(target.Margin, RequestedScale))
    {
        target.Margin = asked.Margin;
        target.ShiftY = asked.ShiftY;
    }
    return target;
}

bool VulkanRenderer::State::ResizeTargets(int scale, const WideMelon::ViewPlace& target)
{
    if (Device->HasFailed())
        return false;
    if (scale == ScaleFactor && target == Target)
        return true;

    // KeepFrameForBlit refuses such a render, so this is a view that changed since, and the compositor follows it here
    Kept = nullptr;
    // a moved shift alone keeps the images, as the next render draws all of them
    const int width = target.Width * scale, height = (192 + 2 * target.Margin) * scale;
    const bool made = (Shown && Targets.Width == width && Targets.Height == height) || MakeTargets(width, height);
    // The picture that stays after a failure keeps its size; without one the frontend still needs a size for its frame.
    if (!made && Shown)
        return false;

    Compositor->SetRenderSettings(GLCompositor::CappedScale(scale, OutputNeed, OutputAnyRatio), scale, target.Width, target.Margin,
                                  target.ShiftX, target.ShiftY);
    if (scale != ScaleFactor)
        CaptureTexel = VulkanSharing::BlitTexel(scale);
    ScaleFactor = scale;
    Target = target;
    TargetsChanged = true;
    return made;
}

// New images and targets with a transparent picture, as a Blit can come before the next render; a failure keeps the old picture.
bool VulkanRenderer::State::MakeTargets(int width, int height)
{
    if (!Frames.WaitAll())
        return false;

    // before the new images, as both sizes together can be too much; the picture on show only needs its color image
    Targets.Destroy();
    VkPicture last;
    for (VkPicture& picture : Pictures)
    {
        if (&picture == Shown)
            last.Color = std::move(picture.Color);
        picture = {};
    }

    VkImageView views[kVkFrames] {};
    bool made = true;
    for (u32 i = 0; i < kVkFrames && made; i++)
    {
        Pictures[i].Color = Sharing->CreateImage(width, height);
        made = Pictures[i].Color != nullptr;
        if (made)
            views[i] = Pictures[i].Color->View;
    }
    made = made && Targets.Resize(*Device, Pipelines, width, height, views) && ClearPicture();
    if (!made)
    {
        LastPicture = std::move(last);
        Shown = LastPicture.Color ? &LastPicture : nullptr;
    }
    return made;
}

bool VulkanRenderer::State::ClearPicture()
{
    VkFrame* frame = Frames.Begin();
    if (!frame)
        return false;
    VkPicture& picture = Pictures[frame->Index];
    picture.Color->RecordAcquire(frame->Cmd);
    RecordVkTransparent(*Device, Pipelines, Targets, *frame);
    picture.Color->RecordRelease(frame->Cmd);
    return SubmitFrame(*frame, picture);
}

// Makes, over some frames, or frees the depth images as the frontend wants depth or not; false after a failure that isn't only the depth's.
bool VulkanRenderer::State::UpdateDepthOut(bool canMake)
{
    if (NeedsDepthOut() == HasDepthOut())
        return true;
    if (!NeedsDepthOut())
        return FreeDepthOut();
    if (!canMake)
        return true;
    // pipelines made ahead, as a failure in the middle of a frame would be the picture's too
    const VkDepthStep step = Pipelines.CreateDepth();
    if (step == VkDepthStep::More || (step == VkDepthStep::Ready && MakeDepthOut()))
        return true;

    // given up on, so no later frame tries again
    DepthFailed = true;
    const char* what = Device->GetErrorPlace();
    if (!Device->Forgive())
        return false;
    Platform::Log(Platform::LogLevel::Error, "Vulkan renderer: the frontend gets no depth (%s)\n", what);
    return FreeDepthOut();
}

bool VulkanRenderer::State::MakeDepthOut()
{
    VkImageView views[kVkFrames] {};
    for (u32 i = 0; i < kVkFrames; i++)
    {
        Pictures[i].Depth = Sharing->CreateImage(Targets.Width, Targets.Height);
        if (!Pictures[i].Depth)
            return false;
        views[i] = Pictures[i].Depth->View;
    }
    return Targets.AddDepthOut(Pipelines, views);
}

bool VulkanRenderer::State::FreeDepthOut()
{
    if (!Frames.WaitAll())
        return false;
    Targets.RemoveDepthOut();
    for (VkPicture& picture : Pictures)
    {
        picture.Depth.reset();
        picture.HasDepth = false;
    }
    return true;
}

// Follows GPU::TexUpscale; without memory for it the textures stay at their own size, and false is a failure of the renderer.
bool VulkanRenderer::State::UpdateUpscale(const GPU& gpu)
{
    // internal resolution 1x has no extra pixels to show upscaled texels with
    const int filter = ScaleFactor > 1 ? std::clamp(gpu.TexUpscale, 0, (int)TexUpscale_xBRZOutlines) : TexUpscale_Off;
    if (filter == UpscaleFilter)
        return true;
    UpscaleFilter = filter;
    UpscaleChanged = true;
    if (!Frames.WaitAll())
        return false;
    Upscaled.reset();
    Textures.DestroyUpscaled();
    if (filter != TexUpscale_Off && Textures.CreateUpscaled())
        Upscaled = std::make_unique<VkUpscaledTextures>(filter);
    else
        Textures.DestroyUpscaled();
    Frames.UseUpscaled(Textures);

    const char* what = Device->GetErrorPlace();
    if (!Device->HasFailed())
        return true;
    if (!Device->Forgive())
        return false;
    Platform::Log(Platform::LogLevel::Error, "Vulkan renderer: textures aren't upscaled (%s)\n", what);
    return true;
}

// The camera that goes with the depth of the scene in Scene.
DepthCamera VulkanRenderer::State::SceneDepthCamera(const GPU3D& gpu3d) noexcept
{
    DepthCamera camera;
    // a scene without polygons has nothing to rebuild, and no focus
    if (Scene->HasPolygons)
    {
        camera = ToDepthCamera(gpu3d.RenderCamera);
        camera.Focus = TextureSets->GetFocus();
    }
    camera.Focus.WBuffer = Scene->WBuffer;
    camera.Focus.Scene = ++DepthScenes;
    return camera;
}

// The picture becomes the one Blits show, unless something fails. Each of its images has its own semaphores.
bool VulkanRenderer::State::SubmitFrame(VkFrame& frame, VkPicture& picture)
{
    VulkanSharedImage* const depth = picture.HasDepth ? picture.Depth.get() : nullptr;
    VkSemaphore wait = VK_NULL_HANDLE, signal = VK_NULL_HANDLE, depthWait = VK_NULL_HANDLE, depthSignal = VK_NULL_HANDLE;
    {
        VkCallTimer timer(Log.GLDone);
        if (!picture.Color->BeforeSubmit(wait, signal) || (depth && !depth->BeforeSubmit(depthWait, depthSignal)))
            return false;
    }
    VkCallTimer timer(Log.Submit);
    if (!Frames.Submit(frame, wait, signal, depthWait, depthSignal) || !picture.Color->AfterSubmit() || (depth && !depth->AfterSubmit()))
        return false;
    Shown = &picture;
    return true;
}

// The compositor's size follows the targets, so a resizing render gets the Blit first.
bool VulkanRenderer::KeepFrameForBlit(const GPU& gpu)
{
    if (S->RequestedScale != S->ScaleFactor || S->FrameTarget(gpu) != S->Target)
        return false;

    S->Kept = S->Shown;
    return true;
}

void VulkanRenderer::SetHiddenTextures(const u32* hashes, u32 count)
{
    S->TextureSets->SetHidden(hashes, count);
}

void VulkanRenderer::SetLightTextures(const u32* hashes, u32 count)
{
    S->TextureSets->SetLight(hashes, count);
}

void VulkanRenderer::SetUiTextures(const u32* hashes, u32 count)
{
    S->TextureSets->SetUi(hashes, count);
}

void VulkanRenderer::SetFocusTextures(const u32* hashes, u32 count)
{
    S->TextureSets->SetFocus(hashes, count);
}

void VulkanRenderer::SetTextureListing(bool on)
{
    S->TextureSets->SetListing(on);
}

const TextureList* VulkanRenderer::GetTextureList() const
{
    return S->TextureSets->GetList();
}

void VulkanRenderer::SetSunShadows(const SunShadows& sun)
{
    S->Sun = sun;
}

void VulkanRenderer::Reset(GPU& gpu)
{
    // Held wings, hi-res capture copies and the filtered 2D map belong to the old scene.
    S->ResetCompositor();
    S->TexMemDirtyAll = true;
    S->TargetsChanged = true;
    // pacing starts over with the new console
    S->PaceFences.Drop();
    S->ResetAdaptive();
}

// As GLRenderer's: the dirty 512-byte chunks since the last render, with the flat copies brought up to date.
void VulkanRenderer::State::SyncTextureMemory(GPU& gpu, VkTextureDirty& dirty)
{
    dirty.Texture = gpu.VRAMDirty_Texture.DeriveState(gpu.VRAMMap_Texture, gpu);
    dirty.Palette = gpu.VRAMDirty_TexPal.DeriveState(gpu.VRAMMap_TexPal, gpu);

    dirty.TextureChanged = gpu.MakeVRAMFlat_TextureCoherent(dirty.Texture);
    dirty.PaletteChanged = gpu.MakeVRAMFlat_TexPalCoherent(dirty.Palette);

    if (TexMemDirtyAll)
    {
        dirty.Texture.SetRange(0, 512*1024 / VRAMDirtyGranularity);
        dirty.Palette.SetRange(0, 96*1024 / VRAMDirtyGranularity);
        dirty.TextureChanged = dirty.PaletteChanged = true;
        TexMemDirtyAll = false;
    }

    // Here and not in DrawFrame, so the hashes also see the changes of a frame that isn't drawn.
    TextureSets->BeginFrame(gpu.VRAMFlat_Texture, gpu.VRAMFlat_TexPal, dirty);
}

// False when the picture would be the same or adaptive 3D leaves the render out, so the next Blits show the last one again.
bool VulkanRenderer::State::NeedsDraw(const GPU& gpu, const VkTextureDirty& dirty) noexcept
{
    // A GLSeams change forces a redraw even for a still scene, so the toggle shows.
    const bool seamsChanged = gpu.GLSeams != SeamsDrawn;
    SeamsDrawn = gpu.GLSeams;
    // depth can be drawn now, and the picture was drawn without
    const bool needsDepth = HasDepthOut() && !(Shown && Shown->HasDepth);
    // what adaptive 3D can't leave out
    const u32 drawWhy = (TargetsChanged ? 1u << AdaptiveWhy_Targets : 0) | (seamsChanged ? 1u << AdaptiveWhy_Seams : 0)
        | (needsDepth ? 1u << AdaptiveWhy_NeedsDepth : 0) | (HasDepthOut() && Sun != SunDrawn ? 1u << AdaptiveWhy_Sun : 0)
        | (TextureSets->HasChanged() || UpscaleChanged || (Upscaled && Upscaled->WantsRedraw(gpu.NDS.NumFrames)) ? 1u << AdaptiveWhy_Textures : 0);
    const bool changed = drawWhy != 0 || dirty.TextureChanged || dirty.PaletteChanged || !gpu.GPU3D.RenderFrameIdentical;
    const bool at215 = gpu.VCount == 215;
    if (!changed && !AdaptiveStale)
    {
        if (at215)
            Cadence.NoteIdentical();
        return false;
    }
    return !at215 || AdaptiveRedraw || KeepsCadence(gpu, changed, drawWhy);
}

// GPU::Adaptive3D, as in GLRenderer::DecideDraw: whether a render at line 215 is drawn, always with a divisor of 1.
bool VulkanRenderer::State::KeepsCadence(const GPU& gpu, bool changed, u32 drawWhy) noexcept
{
    const int divisor = std::clamp(gpu.Adaptive3D, 1, AdaptiveCadence::MaxDivisor);
    const u32 why = divisor == 1 ? 0 : drawWhy | (HasDepthOut() ? 1u << AdaptiveWhy_DepthWanted : 0)
        | AdaptiveSharedWhy(gpu.VCount, AdaptiveRedraw, Kept != nullptr, CapturedSinceRender, gpu.GPU2D_A.CaptureCnt,
                            gpu.GPU3D.CanHalfCameraSkipRender(), PaceFenceQueue::NowNs() - AdaptiveRenderNs);
    const u32 refusedBefore = gpu.Adaptive3DCount.Refused;
    const bool draw = Cadence.Decide(divisor, changed, AdaptiveStale, divisor > 1 && why == 0, gpu.Adaptive3DCount);
    if (gpu.Adaptive3DCount.Refused != refusedBefore)
        gpu.Adaptive3DCount.CountWhy(why);
    if (!draw)
        AdaptiveStale = true;
    return draw;
}

VkSceneInput VulkanRenderer::State::SceneInput(const GPU& gpu) const noexcept
{
    const GPU3D& gpu3d = gpu.GPU3D;
    VkSceneInput input;
    input.Polygons = gpu3d.RenderPolygonRAM.data();
    input.NumPolygons = gpu3d.RenderNumPolygons;
    input.DispCnt = gpu3d.RenderDispCnt;
    input.ClearAttr1 = gpu3d.RenderClearAttr1;
    input.ClearAttr2 = gpu3d.RenderClearAttr2;
    input.FogColor = gpu3d.RenderFogColor;
    input.FogOffset = gpu3d.RenderFogOffset;
    input.FogShift = gpu3d.RenderFogShift;
    input.ToonTable = gpu3d.RenderToonTable;
    input.EdgeTable = gpu3d.RenderEdgeTable;
    input.FogDensityTable = gpu3d.RenderFogDensityTable;
    input.RenderViewWidth = gpu3d.RenderViewWidth;
    input.RenderViewMargin = gpu3d.RenderViewMargin;
    input.RenderViewShiftX = gpu3d.RenderViewShiftX;
    input.RenderViewShiftY = gpu3d.RenderViewShiftY;
    input.TargetWidth = Target.Width;
    input.TargetMargin = Target.Margin;
    input.TargetShiftX = Target.ShiftX;
    input.TargetShiftY = Target.ShiftY;
    input.Scale = ScaleFactor;
    input.Seams = gpu.GLSeams;
    input.EdgeMark = gpu.GLEdgeMark != 0;
    input.EdgeSkip = gpu.GLEdgeSkip != 0;
    input.NoDiscard = gpu.GLNoDiscard;
    input.Scan = TextureScan.get();
    input.Heap = gpu.GLTexCache != 0 ? TexelHeap.get() : nullptr;
    input.Upscaled = Upscaled.get();
    input.TransSkip = gpu.GLTransSkip & 3;
    input.DepthWanted = HasDepthOut();
    if (input.DepthWanted && gpu3d.RenderCamera.Valid)
        input.TagCamera = gpu3d.RenderCamera.Index;
    input.Sets = TextureSets->IsActive() ? TextureSets.get() : nullptr;
    input.Sun = &Sun;
    input.Camera = &gpu3d.RenderCamera;
    input.Cameras = &gpu3d.RenderCameras;
    input.TextureMemory = gpu.VRAMFlat_Texture;
    return input;
}

bool VulkanRenderer::State::DrawFrame(const GPU& gpu, const VkTextureDirty& dirty)
{
    TextureScan->BeginFrame(gpu.VRAMFlat_Texture, dirty);
    TexelHeap->BeginFrame(gpu.VRAMFlat_Texture, gpu.VRAMFlat_TexPal, dirty);
    if (Upscaled)
        Upscaled->BeginFrame(gpu.VRAMFlat_Texture, gpu.VRAMFlat_TexPal, dirty, gpu.NDS.NumFrames);
    TextureSets->BeginScene();
    const VkSceneInput input = SceneInput(gpu);
    BuildVkScene(input, *Scene);
    SunDrawn = Sun;
    BuildVkDrawList(*Scene, *Draws);

    VkFrame* frame;
    {
        VkCallTimer timer(Log.Begin);
        frame = Frames.Begin();
    }
    if (!frame)
        return false;
    Frames.Upload(*frame, *Scene);
    Textures.Upload(frame->Cmd, frame->Index, gpu.VRAMFlat_Texture, gpu.VRAMFlat_TexPal, dirty);
    Textures.UploadHeap(frame->Cmd, frame->Index, *TexelHeap);
    if (Upscaled)
        Textures.UploadUpscaled(frame->Cmd, frame->Index, *Upscaled);

    VkPicture& picture = Pictures[frame->Index];
    picture.HasDepth = input.DepthWanted;
    picture.Camera = input.DepthWanted ? SceneDepthCamera(gpu.GPU3D) : DepthCamera {};
    picture.Color->RecordAcquire(frame->Cmd);
    if (picture.HasDepth)
        picture.Depth->RecordAcquire(frame->Cmd);
    if (!RecordVkScene(*Device, Pipelines, Targets, *frame, *Scene, *Draws))
        return false;
    if (CaptureRenders > 0)
    {
        CaptureRenders--;
        Readback.Record(*frame, picture.Color->Image, picture.Color->View, input.TargetLeft(), input.TargetTop(), ScaleFactor, CaptureTexel);
    }
    else
        Readback.Skip(input.TargetLeft(), input.TargetTop(), ScaleFactor);
    picture.Color->RecordRelease(frame->Cmd);
    if (picture.HasDepth)
        picture.Depth->RecordRelease(frame->Cmd);
    return SubmitFrame(*frame, picture);
}

void VulkanRenderer::RenderFrame(GPU& gpu)
{
    if (HasFailed() || S->ScaleFactor == 0)
        return;

    VkTextureDirty dirty;
    S->SyncTextureMemory(gpu, dirty);

    // Targets match the polygons drawn here, after the frame's Blit; a redraw at line 0 is before it and keeps them.
    if (gpu.VCount == 215)
    {
        if (!S->ResizeTargets(S->RequestedScale, S->FrameTarget(gpu)))
            return;
    }
    // polygons of another view: adaptive 3D can't leave them out, as the frontend shows the new view's part of the targets
    if (gpu.GPU3D.RenderView() != S->DrawnView)
    {
        S->DrawnView = gpu.GPU3D.RenderView();
        S->TargetsChanged = true;
    }
    // a redraw at line 0 has no part in it, so a frame checks for the first depth once
    if (!S->UpdateDepthOut(gpu.VCount == 215))
        return;

    if (!S->UpdateUpscale(gpu))
        return;

    const bool draw = S->NeedsDraw(gpu, dirty);
    if (gpu.VCount == 215)
        S->CapturedSinceRender = false;
    if (!draw)
    {
        S->SkippedDirty.Add(dirty);
        S->Log.Same++;
        return;
    }
    S->AdaptiveStale = false;
    S->AdaptiveRenderNs = PaceFenceQueue::NowNs();
    dirty.Add(S->SkippedDirty);
    S->SkippedDirty = {};
    if (!S->DrawFrame(gpu, dirty))
        return;
    S->TargetsChanged = S->UpscaleChanged = false;
    S->Log.Renders++;
}

bool VulkanRenderer::NeedsShaderCompile()
{
    return S->Pipelines.NeedsCompile();
}

void VulkanRenderer::ShaderCompileStep(int& current, int& count)
{
    S->Pipelines.CompileStep(current, count);
}

void VulkanRenderer::SavePipelineCache()
{
    S->Pipelines.Save();
}

}
