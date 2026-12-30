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
    }
}

void VulkanRenderer::SetViewMargin(int margin) noexcept
{
    S->RequestedViewMargin = std::clamp(margin, 0, WideMelon::MaxMargin);
    if (S->RequestedScale > 0)
        S->ViewMargin = S->ResolveViewMargin(S->RequestedViewMargin, S->ViewWidth, S->RequestedScale);
}

int VulkanRenderer::GetViewWidth() const noexcept
{
    return S->ViewWidth;
}

int VulkanRenderer::GetOutputWidth() const noexcept
{
    return S->TargetWidth;
}

int VulkanRenderer::GetViewMargin() const noexcept
{
    return S->ViewMargin;
}

int VulkanRenderer::GetOutputMargin() const noexcept
{
    return S->TargetMargin;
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

    // Later ones wait for the next render, so the Blit before it still has a picture, which the frontend sizes its frame by.
    if (S->ScaleFactor > 0)
        return;
    // The frontend finds a failure through HasFailed.
    (void)S->ResizeTargets(scale, S->ViewWidth, S->ViewMargin);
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
                                             S->TargetWidth, S->TargetMargin);
    }

    // debug: a line when the cap's outcome or its reason changes
    S->Compositor->LogOutputCap(gpu, frontendNeed);
}

// The view RenderFrame sizes for, which shrinks only after new geometry; there is no view shift, so it is even on both sides.
int VulkanRenderer::State::FrameTargetWidth(const GPU& gpu) noexcept
{
    const int width = std::max(ViewWidth, gpu.GPU3D.RenderViewWidth);
    if (!TargetFits(width, RequestedScale) || (width != WideMelon::NativeWidth && !Compositor->PrepareWide()))
        return ViewWidth;
    return width;
}

int VulkanRenderer::State::FrameTargetMargin(const GPU& gpu, int targetWidth) const noexcept
{
    if (targetWidth == WideMelon::NativeWidth)
        return 0;
    const int viewMargin = gpu.WideY ? ViewMargin : 0;
    const int margin = std::max(viewMargin, gpu.GPU3D.RenderViewMargin);
    return MarginFits(margin, RequestedScale) ? margin : viewMargin;
}

bool VulkanRenderer::State::ResizeTargets(int scale, int width, int margin)
{
    if (Device->HasFailed())
        return false;
    if (scale == ScaleFactor && width == TargetWidth && margin == TargetMargin)
        return true;

    const bool made = MakeTargets(width * scale, (192 + 2 * margin) * scale);
    // The picture that stays after a failure keeps its size; without one the frontend still needs a size for its frame.
    if (!made && Shown)
        return false;

    Compositor->SetRenderSettings(GLCompositor::CappedScale(scale, OutputNeed, OutputAnyRatio), scale, width, margin);
    if (scale != ScaleFactor)
        CaptureTexel = VulkanSharing::BlitTexel(scale);
    ScaleFactor = scale;
    TargetWidth = width;
    TargetMargin = margin;
    TargetsChanged = true;
    return made;
}

// New images and targets with a transparent picture, as a Blit can come before the next render; a failure keeps the old picture.
bool VulkanRenderer::State::MakeTargets(int width, int height)
{
    // KeepFrameForBlit refuses a resizing render, so this is a view that changed since
    Kept = nullptr;
    if (!Frames.WaitAll())
        return false;

    // before the new images, as both sizes together can be too much; the picture on show only needs its color image
    Targets.Destroy();
    std::unique_ptr<VulkanSharedImage> last;
    for (auto& image : Images)
    {
        if (image && image.get() == Shown)
            last = std::move(image);
        image.reset();
    }

    VkImageView views[kVkFrames] {};
    bool made = true;
    for (u32 i = 0; i < kVkFrames && made; i++)
    {
        Images[i] = Sharing->CreateImage(width, height);
        made = Images[i] != nullptr;
        if (made)
            views[i] = Images[i]->View;
    }
    made = made && Targets.Resize(*Device, Pipelines, width, height, views) && ClearPicture();
    if (!made)
        LastImage = std::move(last);
    return made;
}

bool VulkanRenderer::State::ClearPicture()
{
    VkFrame* frame = Frames.Begin();
    if (!frame)
        return false;
    VulkanSharedImage& image = *Images[frame->Index];
    image.RecordAcquire(frame->Cmd);
    RecordVkTransparent(*Device, Pipelines, Targets, *frame);
    image.RecordRelease(frame->Cmd);
    return SubmitFrame(*frame, image);
}

// The image becomes the one Blits show, unless something fails.
bool VulkanRenderer::State::SubmitFrame(VkFrame& frame, VulkanSharedImage& image)
{
    VkSemaphore wait = VK_NULL_HANDLE, signal = VK_NULL_HANDLE;
    {
        VkCallTimer timer(Log.GLDone);
        if (!image.BeforeSubmit(wait, signal))
            return false;
    }
    VkCallTimer timer(Log.Submit);
    if (!Frames.Submit(frame, wait, signal) || !image.AfterSubmit())
        return false;
    Shown = &image;
    return true;
}

// The compositor's size follows the targets, so a resizing render gets the Blit first.
bool VulkanRenderer::KeepFrameForBlit(const GPU& gpu)
{
    const int width = S->FrameTargetWidth(gpu);
    if (S->RequestedScale != S->ScaleFactor || width != S->TargetWidth || S->FrameTargetMargin(gpu, width) != S->TargetMargin)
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
    // what adaptive 3D can't leave out
    const u32 drawWhy = (TargetsChanged ? 1u << AdaptiveWhy_Targets : 0) | (seamsChanged ? 1u << AdaptiveWhy_Seams : 0)
        | (Sun != SunDrawn ? 1u << AdaptiveWhy_Sun : 0) | (TextureSets->HasChanged() ? 1u << AdaptiveWhy_Textures : 0);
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
    const u32 why = divisor == 1 ? 0 : drawWhy | AdaptiveSharedWhy(gpu.VCount, AdaptiveRedraw, Kept != nullptr, CapturedSinceRender,
        gpu.GPU2D_A.CaptureCnt, gpu.GPU3D.CanHalfCameraSkipRender(), PaceFenceQueue::NowNs() - AdaptiveRenderNs);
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
    input.TargetWidth = TargetWidth;
    input.TargetMargin = TargetMargin;
    input.Scale = ScaleFactor;
    input.Seams = gpu.GLSeams;
    input.EdgeMark = gpu.GLEdgeMark != 0;
    input.EdgeSkip = gpu.GLEdgeSkip != 0;
    input.NoDiscard = gpu.GLNoDiscard;
    input.Scan = TextureScan.get();
    input.Heap = gpu.GLTexCache != 0 ? TexelHeap.get() : nullptr;
    input.TransSkip = gpu.GLTransSkip & 3;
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

    VulkanSharedImage& image = *Images[frame->Index];
    image.RecordAcquire(frame->Cmd);
    if (!RecordVkScene(*Device, Pipelines, Targets, *frame, *Scene, *Draws))
        return false;
    if (CaptureRenders > 0)
    {
        CaptureRenders--;
        Readback.Record(*frame, image.Image, image.View, input.TargetLeft(), input.TargetTop(), ScaleFactor, CaptureTexel);
    }
    else
        Readback.Skip(input.TargetLeft(), input.TargetTop(), ScaleFactor);
    image.RecordRelease(frame->Cmd);
    return SubmitFrame(*frame, image);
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
        const int width = S->FrameTargetWidth(gpu);
        if (!S->ResizeTargets(S->RequestedScale, width, S->FrameTargetMargin(gpu, width)))
            return;
    }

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
    S->TargetsChanged = false;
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
