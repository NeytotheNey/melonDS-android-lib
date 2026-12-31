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

// The Vulkan 3D renderer: draws like GLRenderer into images shared with OpenGL, whose compositor finishes the frame

#ifndef GPU3D_VULKAN_H
#define GPU3D_VULKAN_H

#ifdef VKRENDERER_ENABLED
#include <memory>
#include <string>

#include "GPU3D.h"

namespace melonDS
{
class GPU;

// Every call but IsSupported is on the emulator thread with its GL context current; the switches it reads are GPU's GL ones.
class VulkanRenderer : public Renderer3D
{
public:
    // Null when Vulkan or the GL context lacks something, which is logged; nothing is left behind then.
    static std::unique_ptr<VulkanRenderer> New(bool highPriority) noexcept;
    ~VulkanRenderer() override;

    // Whether this device can run it, for the settings: any thread, no GL context; takes up to a few hundred ms, so the caller keeps the answer.
    [[nodiscard]] static bool IsSupported() noexcept;
    // The GPU memory Vulkan holds now, with the images shared with OpenGL, for the frontend's display: any thread.
    [[nodiscard]] static u64 GetGpuMemoryBytes() noexcept;
    // The file the compiled pipelines are kept in, empty for none; set before New.
    static void SetPipelineCachePath(const std::string& path);

    // True after a failure in New's result: it draws nothing new and keeps the last picture until the frontend replaces it.
    [[nodiscard]] bool HasFailed() const noexcept;
    // What failed, for the log and the message, static memory; empty without a failure.
    [[nodiscard]] const char* GetFailure() const noexcept;

    // As GLRenderer's of the same names; a scale or view that doesn't fit the GPU gets the largest that does.
    // After the first, a scale only shows in GetScaleFactor and GetOutputScale from the next render on, like the view in GetOutputWidth.
    void SetRenderSettings(int scale) noexcept;
    [[nodiscard]] int GetScaleFactor() const noexcept;
    void SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept;
    [[nodiscard]] int GetOutputScale() const noexcept;
    void SetViewWidth(int width) noexcept;
    void SetViewMargin(int margin) noexcept;
    void SetViewShift(int x, int y) noexcept;
    [[nodiscard]] int GetViewWidth() const noexcept override;
    [[nodiscard]] int GetOutputWidth() const noexcept override;
    [[nodiscard]] int GetViewMargin() const noexcept override;
    [[nodiscard]] int GetOutputMargin() const noexcept override;
    [[nodiscard]] int GetViewShiftX() const noexcept override;
    [[nodiscard]] int GetViewShiftY() const noexcept override;
    [[nodiscard]] int GetOutputShiftX() const noexcept override;
    [[nodiscard]] int GetOutputShiftY() const noexcept override;
    // Whether targets of WideMelon's widest and tallest view fit the GPU at this scale, so a wider view keeps its width.
    [[nodiscard]] bool FitsWidestView() const noexcept;

    void SetHiddenTextures(const u32* hashes, u32 count) override;
    void SetLightTextures(const u32* hashes, u32 count) override;
    void SetUiTextures(const u32* hashes, u32 count) override;
    void SetFocusTextures(const u32* hashes, u32 count) override;
    void SetTextureListing(bool on) override;
    [[nodiscard]] const TextureList* GetTextureList() const override;

    void Reset(GPU& gpu) override;
    void Stop(const GPU& gpu) override;
    void SavestateLoaded() override;

    // Copies what it draws and submits it before returning, so nothing reads the polygons after.
    void RenderFrame(GPU& gpu) override;
    [[nodiscard]] bool CanDrawReplayedScene() const noexcept override { return true; }

    // GetLine asks for the readback, which goes with the renders from then on.
    void PrepareCaptureFrame() override {}
    u32* GetLine(int line) override;
    void FlushCommands() override;
    [[nodiscard]] bool SupportsBlitAfterRender() const noexcept override { return true; }
    bool KeepFrameForBlit(const GPU& gpu) override;
    [[nodiscard]] bool NeedsCaptureRedraw() const noexcept override;
    void RedrawSkippedFrame(GPU& gpu) override;
    // The render at line 215 has the readback already, so there is no PrepareEarlyCaptureFrame, and line 0 has nothing to submit.
    bool TakeEarlyCaptureFrame(bool use) override;

    void Blit(const GPU& gpu) override;
    // From the compositor during Blit, once or more: binds the 3D picture to the active unit.
    void SetupAccelFrame() override;
    // The same for the depth of that picture, false when it has none.
    bool SetupAccelDepth(DepthCamera& camera) override;
    void SetOutputTexture(int buffer, u32 texture) override;
    void SetOutputDepthTexture(int buffer, u32 texture) override;
    bool PrepareDepthEffects() override;
    void SetSunShadows(const SunShadows& sun) override;
    bool TakeOutputLayout(int buffer, OutputLayout& layout) override;
    [[nodiscard]] bool RunsHiresCapture(int debug) const noexcept override;

    bool NeedsShaderCompile() override;
    void ShaderCompileStep(int& current, int& count) override;
    // Writes the pipelines made since the last time to the cache file, for a paused app, which can be killed; nothing without new ones.
    void SavePipelineCache();

private:
    // GPU3D_Vulkan_Internal.h
    struct State;
    explicit VulkanRenderer(std::unique_ptr<State>&& state) noexcept;
    std::unique_ptr<State> S;
};

}
#endif

#endif
