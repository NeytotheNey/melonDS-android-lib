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

#pragma once

#include "OpenGLSupport.h"
// DepthCamera, which the depth pass keeps with each buffer
#include "GPU3D.h"
#include "WideMelon.h"

#include <array>
#include <optional>
#include <string>
#include <vector>

namespace melonDS
{
class GPU;
struct OutputLayout;
struct Shadow2DRecorder;
struct HiresCaptureRecord;
struct RenderSettings;
class GLRenderer;
class Renderer3D;

// What a Blit reads that the emulated frame changes later, kept by value as a GLThread can run it later.
struct GLBlitInputs
{
    GLBlitInputs(const GPU& gpu) noexcept;

    int BackBuf;
    u8 HiresCapWrites, HiresCapWritesInCapture, NativeCapturedSincePass;
    bool ScreenSwap;
    bool WideWeatherFrame;
    bool Comp1xFrontend;
    int CompShownHalves;
    const HiresCaptureRecord* Record;
    // the 2D jobs a queued Blit waits for
    u32 Last2DJob;
    // false when the GPU 2D shadow can't draw a line, and then nothing reads its recorder
    bool Shadow2D = true;
};

class GLCompositor
{
public:
    static std::optional<GLCompositor> New() noexcept;
    GLCompositor(const GLCompositor&) = delete;
    GLCompositor& operator=(const GLCompositor&) = delete;
    GLCompositor(GLCompositor&&) noexcept;
    GLCompositor& operator=(GLCompositor&&) = delete;
    ~GLCompositor();

    void SetScaleFactor(int scale) noexcept;
    // the output's scale, which with GPU::OutputCap can be below the 3D's (see SetRenderSettings)
    [[nodiscard]] int GetScaleFactor() const noexcept { return Scale; }
    [[nodiscard]] int GetScale3D() const noexcept { return Scale3D; }

    void SetRenderSettings(int scale, int scale3D, int viewWidth, int margin, int shiftX = 0, int shiftY = 0) noexcept;
    // OutputCap: the output scale for 3D at [scale] when the frontend needs [need]x; need 0 or no fit keeps scale.
    [[nodiscard]] static int CappedScale(int scale, int need, bool anyRatio) noexcept;
    // GPU::OutputCap: whether CappedScale may take a scale that doesn't divide the 3D's (bit 2 always, bit 4 never, else when debanding)
    [[nodiscard]] bool OutputAnyRatio(const GPU& gpu, const char** why = nullptr) const noexcept;
    // GPU::OutputCap: the need the renderers cap the output by, from the frontend or GPU::OutputCapNeed, 0 for no cap
    [[nodiscard]] int OutputNeed(const GPU& gpu, int frontendNeed) const noexcept;
    // OutputCap3D: the mode the capped draw and capture pass use from now on; builds needed programs once.
    void SetOutputCap3D(const GPU& gpu) noexcept;
    // Debug: logs the cap's outcome and why, one line per change; cheap in frames that change nothing.
    void LogOutputCap(const GPU& gpu, int frontendNeed) noexcept;
    [[nodiscard]] int GetViewWidth() const noexcept { return ViewWidth; }
    [[nodiscard]] int GetMargin() const noexcept { return Margin; }
    bool PrepareWide() noexcept;

    void Stop(const GPU& gpu) noexcept;
    void RenderFrame(const GPU& gpu, Renderer3D& renderer) noexcept { RenderFrame(gpu, renderer, GLBlitInputs(gpu)); }
    void RenderFrame(const GPU& gpu, Renderer3D& renderer, const GLBlitInputs& in) noexcept;
    // Whether PrepareShadow2D could draw a line of this back buffer or logs, which reads live 2D memory.
    [[nodiscard]] bool MayDrawShadow2D(const GPU& gpu, int backbuf) const noexcept;
    // PrepareWide's program is built or failed, so calling it again makes no GL calls
    [[nodiscard]] bool IsWideTried() const noexcept { return CompShaderWide || CompShaderWideFailed; }
    // a bit for each failed build that changes SetOutputNeed's outcome
    [[nodiscard]] int GetFailedBits() const noexcept { return (Shadow.Failed ? 1 : 0) | (Filter2D.Failed ? 2 : 0); }
    void SetOutputTexture(int buf, GLuint texture);
    void BindOutputTexture(int buf);
    // see Renderer3D::SetOutputDepthTexture
    void SetOutputDepthTexture(int buf, GLuint texture) noexcept;
    // see Renderer3D::PrepareDepthEffects
    bool PrepareDepthEffects() noexcept;
    // GPU::Comp1x: see Renderer3D::TakeOutputLayout
    bool TakeOutputLayout(int buf, OutputLayout& layout) noexcept;
    // Drops the held WideMelon wings for a reset or savestate load; CPU state only, no GL context needed.
    void ResetWingHold() noexcept;
    // Drops the hi-res capture copies for a reset or load; CPU state only, the textures stay.
    void ResetHiresCapture() noexcept;
    // Makes the next frame redo the filtered 2D map, for a reset or load; CPU state only.
    void ResetFilter2D() noexcept;
    // Makes the next frame with GPU 2D shadow lines upload all their memory again, for a reset or load.
    void ResetShadow2D() noexcept;
    // Whether the capture pass would run now: above 1x or in check mode, and the capture program hasn't failed.
    [[nodiscard]] bool RunsHiresCapture(int debug) const noexcept
    {
        bool failed = Scale3D != Scale ? HiresCap.Down3D[Down3DVariant()].Failed && HiresCap.Down3D[0].Failed
                                       : HiresCap.ShaderFailed;
        return (Scale > 1 || debug >= 2) && !failed;
    }

    // the fragment shader sources, as assembled around kCompositePixelFS
    static std::string CompositorFS();
    // OutputCap: the 256 or wide view's program for an output below the 3D's scale, in OutputCap3D mode [mode].
    static std::string Down3DFS(int mode, bool wide, bool filter = false);
    static std::string HiresCaptureFS();
    // GPU::OutputCap: the hi-res capture pass's program for a capped output, in GPU::OutputCap3D mode [mode]
    static std::string HiresCaptureDown3DFS(int mode);
    // The GPU 2D shadow programs' fragment shaders: middle-only composite, wide, check, and the OBJ pass.
    static std::string Shadow2DFS(int variant);
    static std::string Shadow2DObjFS();

    // GPU::Filter2DRows: rows First to Last of a filtered 2D target (see RunFilter2D)
    struct Filter2DRowRun { int First, Last; };
private:
    GLCompositor(GLuint CompShader) noexcept;

    // the inputs of the RenderFrame that runs now
    const GLBlitInputs* In = nullptr;

    // Debug only: the renderer whose GPU timers time the compositor's parts; null otherwise.
    Renderer3D* GPUTimers = nullptr;
    void BeginGPUTimer(int pass) noexcept;

    // GPU::CompClear: right before the main draw, drops the output's old contents (see RenderFrame)
    void ClearOutput(int mode) noexcept;

    // GPU::Comp1x (experiment K2c, see RenderFrame and PickComp1x). why a frame has no half at 1x, for the COMP1X log
    enum Comp1xOff
    {
        Comp1xOn,           // it could have: the halves that were plain are
        Comp1xOffFront,     // the frontend can't show a half at 1x (GPU::Comp1xFrontend)
        Comp1xOffScale,     // the output is at 1x anyway
        Comp1xOffView,      // a 256 view in mode 1
        Comp1xOffLines,     // the frame has no lines, so the screen texture is an older frame's
        Comp1xOffFilter,    // filtered 2D the map's scale can't do (K3): the output's scale isn't a multiple
                            // of the map's above it, or Filter2D 3's 256 view
        Comp1xOffShadow,    // the GPU 2D shadow draws over the output
        Comp1xOffMargin,    // the output has a vertical margin (camera stage 2), which the 1x halves don't
        Comp1xOff_Count
    };
    struct Comp1xState
    {
        // what the last draw into each buffer left, and whether TakeOutputLayout has had it yet
        std::array<int, 2> Halves {};
        std::array<int, 2> DrawnHalves {3, 3};
        std::array<std::array<u64, 2>, 2> PictureIds {};
        std::array<int, 2> Scale {};
        std::array<int, 2> HalfScale {};
        std::array<bool, 2> Drawn {};
        // and for the WideMelon camera (OutputLayout::TopWingLines and TopMargin)
        std::array<int, 2> TopWingLines {};
        std::array<int, 2> TopMargin {};

        // The check mode's target, made on the first check and freed when the switch is off.
        GLuint CheckTex = 0, CheckFB = 0;
        int CheckW = 0, CheckScale = 0;
        u32 CheckFrames = 0;
        bool CheckFailed = false;

        // the COMP1X log, with GPU::SceneStats, GPU::GLTimers or in the check mode
        s64 LogStartNs = 0;
        u32 LogFrames = 0;
        std::array<u32, 3> LogHalves {};    // frames with only the top half at 1x, only the bottom one, both
        std::array<u32, Comp1xOff_Count> LogOff {};
        u32 LogFiltered = 0;                // of those, frames whose halves were filtered, at the map's scale
        u32 Checks = 0, CheckPixels = 0, Mismatches = 0, MismatchNative = 0;
        // whether the buffer's depth texture got this draw's depth (OutputLayout::HasDepth), and the camera it was drawn with
        std::array<bool, 2> HasDepth {};
        std::array<DepthCamera, 2> Camera {};
    };
    Comp1xState OneX {};

    // the field edge carry's check (GPU::WideField 4), run after the main and shadow draws; Rows has a bit per output line
    struct WideFieldState
    {
        std::array<u32, 24> Rows {};
        std::vector<u8> Readback;
        u32 Frames = 0, CarriedFrames = 0, LeftRows = 0, RightRows = 0, Checks = 0, Mismatches = 0;
    };
    WideFieldState WideField {};
    void RunWideFieldCheck(int backbuf) noexcept;
    void CheckWideField(int backbuf) noexcept;
    void LogWideField(u32 left, u32 right) noexcept;

    // The frontend's depth of field: its texture, framebuffer and depth pass program per view; a failure leaves the frame without depth.
    struct DepthProgram
    {
        GLuint Program = 0;
        GLint ScaleLoc = -1, HiresCapLoc = -1, WideRatioLoc = -1, WideOffsetLoc = -1, WideShiftLoc = -1, WideTopLoc = -1;
        GLint WideWeatherLoc = -1;
    };
    struct DepthOutState
    {
        std::array<GLuint, 2> Tex {};
        std::array<GLuint, 2> FB {};
        std::array<GLuint, 2> Attached {};
        std::array<bool, 2> Complete {};
        std::array<DepthProgram, 2> Programs {};
        std::array<bool, 2> Failed {};
    };
    DepthOutState DepthOut {};
    static constexpr int DepthUnit = 4;
    bool BuildDepthProgram(bool wide) noexcept;
    bool RenderDepth(Renderer3D& renderer, int backbuf, bool hiresDisplay, int halvesAt1x) noexcept;
    void FreeDepthOut() noexcept;

    // How a frame's halves at 1x are drawn: the main draw's program at DrawScale, with uniform locations.
    struct SmallHalfDraw
    {
        int DrawScale = 1;
        GLuint ScaleLoc = 0;
        GLint RowOffsetLoc = -1;
    };
    bool IsPlainHalf(const GPU& gpu, int backbuf, int half, bool wingHold, bool hiresDisplay, bool ctrlCopied) const noexcept;
    int PlainHalves(const GPU& gpu, int backbuf, bool wingHold, bool hiresDisplay, bool ctrlCopied) const noexcept;
    void DrawHalfAt1x(int half, int y, const SmallHalfDraw& draw) noexcept;
    void EndHalvesAt1x(const SmallHalfDraw& draw) noexcept;
    void CheckComp1x(int backbuf, int halves, const SmallHalfDraw& draw) noexcept;
    void LogComp1x(const GPU& gpu) noexcept;
    void FreeComp1xCheck() noexcept;

    // GPU::SkipScreen: what shapes a plain half's output besides its lines
    using PictureSettings = std::array<int, 13>;
    // The last plain picture of a half: its lines with the control words the shader read. A copy, as the 2D thread writes the frame's.
    struct HalfPicture
    {
        u64 Id = 0;                     // 0 for no picture
        PictureSettings Settings {};
        std::vector<u32> Lines;
        u32 ChangedRun = 0;             // frames in a row that didn't match it
    };
    struct PictureState
    {
        std::array<HalfPicture, 2> Halves {};

        // the SKIPSCREEN log, with GPU::SceneStats or GPU::GLTimers
        s64 LogStartNs = 0;
        u32 LogFrames = 0;
        std::array<u32, 2> LogSame {};
        s64 LogNs = 0, LogMaxNs = 0;
    };
    PictureState Pictures {};
    u64 PictureId(const GPU& gpu, int backbuf, int half, const PictureSettings& settings, bool wingHold, bool hiresDisplay,
                  bool ctrlCopied) noexcept;
    void PickPictureIds(const GPU& gpu, int backbuf, bool wingHold, bool hiresDisplay, bool ctrlCopied, int filterPasses,
                        int capMode, int shadowLines, int halves, int halvesAt1x, int smallScale) noexcept;
    void LogPictures(s64 startNs, s64 endNs) noexcept;

    int Scale = 0;
    // OutputCap: the 3D's scale, Scale times the ratio the DOWN3D program averages over.
    int Scale3D = 0;
    // OutputCap: Scale3D / Scale in lowest terms, p / q, for the DOWN3D programs' u3DRatio.
    void Down3DRatio(int& p, int& q) const noexcept;
    int ViewWidth = 256;
    // The vertical margin and the output rows where the top half's DS line 0 and the bottom half start.
    int Margin = 0;
    // The view shift: columns left and right of the native 256, and rows above DS line 0.
    int ShiftX = 0, ShiftY = 0;
    [[nodiscard]] int WingLeft() const noexcept { return (ViewWidth - 256) / 2 + ShiftX; }
    [[nodiscard]] int WingRight() const noexcept { return (ViewWidth - 256) / 2 - ShiftX; }
    [[nodiscard]] int RowsAbove() const noexcept { return Margin + ShiftY; }
    [[nodiscard]] int TopRows() const noexcept { return 192 + 2 * Margin; }
    [[nodiscard]] int HalfLineRow(int half) const noexcept { return half ? TopRows() + 2 : RowsAbove(); }
    int ScreenH = 0, ScreenW = 0;

    GLuint CompShader {};
    GLuint CompScaleLoc = 0;
    GLuint CompHiresCapLoc = 0;
    bool CompShaderForHighScale = false;
    // GL_RENDERER names a Tegra GPU, where fractional DOWN3D costs more than debandfold saves
    bool IsTegra = false;
    void SetupCompShader() noexcept;
    void BuildCompShader(bool highScale) noexcept;

    // OutputCap: highp DOWN3D programs per view and OutputCap3D mode, made when first needed, never per frame.
    struct Down3DProgram
    {
        GLuint Program {};
        bool Failed = false;
        GLuint ScaleLoc = 0;
        GLuint RatioLoc = 0;
        GLuint HiresCapLoc = 0;
        GLuint WideRatioLoc = 0;
        GLuint WideOffsetLoc = 0;
        GLint WideMarginLoc = -1;
        GLint WideShiftLoc = -1;
        GLint WideTopLoc = -1;
        GLint WideWeatherLoc = -1;
        // filtered 2D's (FILTER2D, in Filter2DState::Down3D) only: uFilterMapScale and uFilterRowOffset
        GLint MapScaleLoc = -1;
        GLint RowOffsetLoc = -1;
    };
    std::array<std::array<Down3DProgram, 4>, 2> Down3D {};
    // The OutputCap3D mode last given to SetOutputCap3D, and whether hi-res capture and filtered 2D were on.
    int Down3DMode = 0;
    bool Down3DHiresCapture = false;
    bool Down3DFilter2D = false;
    // the output scale SetRenderSettings was last asked for, which SetOutputCap3D asks for again
    int AskedScale = 0;
    // OutputCap3D 1 and 3: a GL_LINEAR sampler bound to unit 1 only for the capped draws, so the 3D stays GL_NEAREST elsewhere.
    GLuint Down3DSampler {};
    // [filter]: filtered 2D's variant (FILTER2D, Filter2DState::Down3D)
    bool PrepareDown3D(bool wide, int mode, bool filter = false) noexcept;
    // What a capped output needs: the view's program and, with hi-res capture on, the capture pass's; false if the view's failed.
    bool PrepareCapped(bool wide, int mode) noexcept;
    // With filtered 2D on, also the filtered program in mode [mode] or the exact one; false when neither built.
    bool PrepareCappedFilter(bool wide, int mode) noexcept;
    void MakeDown3DSampler() noexcept;
    // the mode the capped draw uses: Down3DMode once the view's program for it built, the exact one otherwise
    [[nodiscard]] int Down3DVariant() const noexcept { return Down3D[ViewWidth != 256][Down3DMode].Program ? Down3DMode : 0; }
    // the same for the capped filtered draw (Filter2DState::Down3D)
    [[nodiscard]] int Down3DFilterVariant() const noexcept
    {
        return Filter2D.Down3D[ViewWidth != 256][Down3DMode].Program ? Down3DMode : 0;
    }

    // GPU::OutputCap: what LogOutputCap's last line said, so it only logs changes
    struct OutputCapLogLine
    {
        const char* Reason = nullptr;
        // Mode is the one the capped draw uses, AskedMode GPU::OutputCap3D
        int Need = -1, FrontendNeed = -1, Scale = -1, Scale3D = -1, ViewWidth = -1, Mode = -1, AskedMode = -1, HiresCapture = -1,
            Filter2D = -1;
        // whether a ratio that isn't whole may be taken, and why (OutputAnyRatio)
        const char* Ratios = nullptr;
        bool operator==(const OutputCapLogLine& other) const noexcept
        {
            return Reason == other.Reason && Need == other.Need && FrontendNeed == other.FrontendNeed && Scale == other.Scale
                && Scale3D == other.Scale3D && ViewWidth == other.ViewWidth && Mode == other.Mode
                && AskedMode == other.AskedMode && HiresCapture == other.HiresCapture && Filter2D == other.Filter2D
                && Ratios == other.Ratios;
        }
    };
    OutputCapLogLine OutputCapLogged {};

    // the texture units of the images hi-res lines show (see PrepareHiresDisplay)
    static constexpr int HiresBankUnit = 3;
    static constexpr int HiresStreamUnit = 8;

    GLuint CompShaderWide {};
    bool CompShaderWideFailed = false;
    GLuint CompWideScaleLoc = 0;
    GLuint CompWideRatioLoc = 0;
    GLuint CompWideOffsetLoc = 0;
    GLuint CompWideHiresCapLoc = 0;
    GLint CompWideMarginLoc = -1;
    GLint CompWideShiftLoc = -1;
    GLint CompWideTopLoc = -1;
    GLint CompWideWeatherLoc = -1;

    // The wide programs' wing planes: GL_RGBA8UI, 6 texels per line, uploaded with the frame's lines.
    static constexpr int WingPlanesUnit = 10;
    GLuint WingPlanesTex = 0;

    // The frame's weather layer (GL_RGBA8UI 256 x 192), uploaded only in frames that have it; a unit nothing else binds.
    static constexpr int WideWeatherUnit = 16;
    GLuint WideWeatherTex = 0;
    // whether this frame's wings show it, for the shadow's and the depth pass's programs
    bool WideWeatherShown = false;
    // uploads and binds the frame's layer, from unit A's buffer; false when the frame has none
    bool PrepareWideWeather(const GPU& gpu, int backbuf) noexcept;

    // Wing hold: games with 3D on both screens swap unit A each frame, so in-between frames reuse the last 3D wings from HeldWingsTex.
    static constexpr int WingHoldNever = 1000;
    struct WingHoldHalf
    {
        int SinceLive = WingHoldNever;  // frames since this half last had unit A's 3D (bit 22)
        int SinceCopy = WingHoldNever;  // frames since they were copied to HeldWingsTex
        int HoldRun = 0;                // frames held in a row
        std::array<u32, 6> CopyLines {};// the copied frame's lines that had 3D wings
    };
    std::array<WingHoldHalf, 2> WingHold {};
    std::array<bool, 2> WingCopy {};
    std::array<u32, 12> WingHoldLines {};   // one bit per output line (0-383): held
    static constexpr u32 WingHeldBit = 1u << 13;
    static constexpr u32 HiresDisplayFlag = 1u << 7;
    static constexpr u32 HiresStreamBit = 1u << 5;
    static constexpr u32 HiresDisplayBits = 0xE0;
    std::array<u32, 384> CtrlWords {};
    GLuint HeldWingsTex = 0;
    GLuint HeldWingsFB = 0;
    int HeldWingsW = 0, HeldWingsH = 0;

    // returns the top screen's lines with 3D wings, held ones included (OutputLayout::TopWingLines)
    int PrepareWingHold(const GPU& gpu, int backbuf) noexcept;
    // Where the wings are in HeldWingsTex: side by side, or with a margin where they are in the output.
    struct HeldWingsLayout
    {
        int Left, Right, Margin, Above;
        [[nodiscard]] int Width() const noexcept { return Left + Right + (Margin ? 256 : 0); }
        [[nodiscard]] int RightX() const noexcept { return Width() - Right; }
        [[nodiscard]] int Below() const noexcept { return 2 * Margin - Above; }
        // line 0 of a half, as HalfLineRow
        [[nodiscard]] int LineRow(int half) const noexcept { return half == 0 ? Above : 192 + 2 * Margin + 2; }
    };
    [[nodiscard]] HeldWingsLayout CurrentHeldLayout() const noexcept { return {WingLeft(), WingRight(), Margin, RowsAbove()}; }
    void CreateHeldWings(int width) noexcept;
    void MoveHeldWings(const HeldWingsLayout& from) noexcept;
    void CopyHeldWings(int backbuf) noexcept;

    // Hi-res display capture: one GL_R16UI copy per capture bank (A-D) at the output scale, valid only over the rows its last pass wrote.
    struct HiresBankState
    {
        bool Valid = false;
        int RowStart = 0;
        int Rows = 0;

        bool Covers(int row) const noexcept { return Valid && row >= RowStart && row < RowStart + Rows; }
    };
    // The native words of the capture a texture holds, and the rows it covered; a line equal to them proves it shows that image.
    struct HiresNativeRows
    {
        HiresBankState State;
        std::vector<u16> Words;
    };
    // HiresCapSkip_Count in GPU.h (checked in GPU_OpenGL_HiresCapture.cpp)
    static constexpr int HiresCapSkipCount = 10;
    struct HiresCaptureState
    {
        std::array<HiresBankState, 4> Banks {};
        std::array<GLuint, 4> BankTex {};
        // The pass draws here, then swaps it with the destination's texture, so a capture reading its own destination sees the old copy.
        GLuint ScratchTex = 0;
        std::array<HiresNativeRows, 4> BankNative {};
        HiresNativeRows ScratchNative {};
        GLuint PassFB = 0;
        GLuint PlanesTex = 0;   // GL_RGBA8UI 770x192: the record's planes, then 2 control texels per line
        GLuint SrcBTex = 0;     // GL_R16UI 256x192: the record's native source B words

        GLuint Shader = 0;
        bool ShaderFailed = false;
        GLuint ScaleLoc = 0, WideOffsetLoc = 0, DstRowLoc = 0;
        GLint WideTopLoc = -1;
        // OutputCap: capture pass programs for a capped output, one per OutputCap3D mode, made with the compositor's or on first need.
        struct Down3DShader
        {
            GLuint Program = 0;
            bool Failed = false;
            GLuint ScaleLoc = 0, WideOffsetLoc = 0, DstRowLoc = 0, RatioLoc = 0;
            GLint WideTopLoc = -1;
        };
        std::array<Down3DShader, 4> Down3D {};

        // the bank the frame's VRAM display lines show from (bound on unit 3), or -1
        int ShowBank = -1;
        // The image the frame's regular display lines show from (unit 8): a bank's, the scratch one's, or -1.
        int StreamSource = -1;
        // GPU::ScreenSwap of the last frame, or -1 after a reset
        int LastScreenSwap = -1;
        // the last frame with regular display lines to tell by had no image that most of them match
        bool StreamMissed = false;

        // the HIRESCAP log, GPU::HiresCaptureDebug only
        s64 LogStartNs = 0;
        u32 Passes = 0, Captures = 0, LinesShown = 0, LinesCandidate = 0, LinesHiresB = 0, LinesNativeB = 0;
        u32 LinesStream = 0, LinesSwapNative = 0;
        std::array<u32, HiresCapSkipCount> Skips {};
        u32 CheckCount = 0;
    };
    static constexpr int HiresStreamScratch = 4;
    HiresCaptureState HiresCap {};
    std::array<u32, 192*2> HiresCapCtrl {};

    bool PrepareHiresDisplay(const GPU& gpu, int backbuf, bool ctrlCopied) noexcept;
    void PrepareHiresStream(const GPU& gpu, int backbuf) noexcept;
    void RunHiresCapture(const GPU& gpu, int backbuf) noexcept;
    bool PrepareHiresCaptureShader() noexcept;
    bool PrepareHiresCaptureDown3D(int mode) noexcept;
    static GLuint MakeHiresTexture(GLenum format, int width, int height) noexcept;
    void FreeHiresBanks() noexcept;
    void FreeHiresCapture() noexcept;
    void LogHiresCapture() noexcept;
#ifdef MELONADE_DEBUG_TOOLS
    void CheckHiresCapture(const u8* bankNative, int bank, int rowStart, int rows) noexcept;
#endif

    // Filtered 2D: everything here is made on first need; the map is at the scale the full-scale draw would use.
    static constexpr int Filter2DMapUnit = 9;
    struct Filter2DProgram
    {
        GLuint Program = 0;
        GLuint ScaleLoc = 0, RatioLoc = 0, OffsetLoc = 0, HiresCapLoc = 0, MapScaleLoc = 0, IdentityLoc = 0;
        GLint RowOffsetLoc = -1;
        GLint MarginLoc = -1;
        GLint ShiftLoc = -1;
        GLint TopLoc = -1;
        GLint WideWeatherLoc = -1;
    };
    struct Filter2DState
    {
        GLuint KeyTex = 0, KeyFB = 0;       // GL_RG32UI 256x384: each native pixel's texel
        GLuint Map2xTex = 0, Map2xFB = 0;   // GL_RG32UI 512x768: the first pass's, when a second one reads it
        GLuint MapTex = 0, MapFB = 0;       // GL_R16UI 256x384 at MapScale: what the compositor reads
        int MapScale = 0;
        // What's in MapTex: the passes that made it (0 for nothing), whether they wrote identity coordinates, and the keys they read.
        int MapPasses = 0;
        bool MapIdentity = false;
        std::vector<u32> Keys;
        // Filter2DRows: the lines whose keys last changed and the row runs each pass redraws, kept for their capacity.
        std::array<bool, 384> LineChanged {};
        std::array<std::vector<Filter2DRowRun>, 3> Runs {};
        u32 RowCheckRuns = 0;

        bool Failed = false;                // a program didn't build or a target isn't complete
        // OutputCap: DOWN3D programs with FILTER2D for a capped output, [wide][mode]; one that fails only drops the cap, not the filter.
        std::array<std::array<Down3DProgram, 4>, 2> Down3D {};
        GLuint KeyShader = 0;
        GLuint KeyHiresCapLoc = 0;
        GLuint MmpxShader = 0;
        GLuint MmpxSrcWLoc = 0, MmpxScreenHLoc = 0, MmpxIdentityLoc = 0;
        std::array<Filter2DProgram, 2> Comp {}; // middle only, wide

        // the FILTER2D log, GPU::Filter2DLogging only
        s64 LogStartNs = 0;
        u32 LogFrames = 0;
        u32 LogRan = 0, LogSkipped = 0, LogChangedLines = 0;
        s64 LogCheckNs = 0, LogCheckMaxNs = 0;
        // Of the frames that ran: how many redrew only some rows, rows per pass, and Filter2DRows 2 check results.
        u32 LogPartial = 0;
        std::array<u64, 3> LogRows {};
        u32 LogRowChecks = 0, LogRowMismatches = 0;
    };
    Filter2DState Filter2D {};

    int PrepareFilter2D(const GPU& gpu, bool hasFramebuffers) noexcept;
    bool PrepareFilter2DShaders(bool wide) noexcept;
    bool MakeFilter2DTarget(GLuint& texture, GLuint& fb, GLenum format, int width, int height) noexcept;
    int UpdateFilter2DKeys(const GPU& gpu, int backbuf, bool hiresDisplay, bool ctrlCopied) noexcept;
    void RunFilter2D(const GPU& gpu, int backbuf, bool hiresDisplay, bool ctrlCopied, int passes) noexcept;
    void DrawFilter2DPasses(bool hiresDisplay, bool identity, int passes, bool full) noexcept;
    void CheckFilter2DRows(bool hiresDisplay, bool identity, int passes) noexcept;
    void FreeFilter2DTextures() noexcept;
    void FreeFilter2D() noexcept;
    void LogFilter2D(const GPU& gpu, int passes) noexcept;

    // The GPU 2D shadow renderer's state, while GPU::Shadow2D is on; made on the first frame that draws a line.
    static constexpr int Shadow2DMemUnit = 11;
    static constexpr int Shadow2DStateUnit = 12;
    static constexpr int Shadow2DObjUnit = 13;
    static constexpr int Shadow2DPlanesUnit = 15;
    // The shadow programs: composite, planes pass and affine composite, each in a middle-only and a wide variant.
    enum { Shadow2DComp, Shadow2DCompWide, Shadow2DPlanes, Shadow2DPlanesWide, Shadow2DAffine, Shadow2DAffineWide,
           Shadow2DPrograms };
    struct Shadow2DProgram
    {
        GLuint Program = 0;
        GLint ScaleLoc = -1, WideOffsetLoc = -1, ObjOffsetLoc = -1, WideMarginLoc = -1, WideTopLoc = -1, WideWeatherLoc = -1;
        // the affine composite's run constants (Shadow2D::PackAffineLine)
        GLint AffineRefLoc = -1, AffineRot2Loc = -1, AffineRot3Loc = -1, AffineLineLoc = -1, AffineRowLoc = -1;
        GLint AffinePerLineLoc = -1;
    };
    // a run of lines the affine composite draws with its first line's constants
    struct AffineRun
    {
        u32 Constants[12];                  // Shadow2D::AffineWords
        int Row = 0;                        // the first line's PlanesTex row
        bool PerLine = false;               // the shader reads each line's constants from its block
    };
    struct Shadow2DState
    {
        GLuint MemTex = 0;                  // GL_R32UI 256 x Shadow2D::MemRows: flats, extended palettes, palette
        u32 MemGeneration = 0;              // the recorder's Generation MemTex holds, 0 for none
        u32 PatchedStart = 0, PatchedEnd = 0; // the pages of it that hold the recorder's WideMap entries
        GLuint StateTex = 0;                // GL_RGBA32UI 8x384: the frame's state blocks, F_Drawn set
        // GL_RG32UI ViewWidth x 768 (Shadow2D::ObjRows: the OBJ line, then the OBJ window), and its 16-bit depth
        GLuint ObjTex = 0, ObjDepth = 0, ObjFB = 0;
        int ObjW = 0;
        GLuint InstanceBuffer = 0, InstanceVAO = 0;
        GLuint QuadBuffer = 0, QuadVAO = 0;
        // GL_RGBA32UI ViewWidth x 384: each drawn native pixel's planes 0-2; StackTex is PlanesFB's second target.
        GLuint PlanesTex = 0, StackTex = 0, PlanesFB = 0;
        int PlanesW = 0;
        int PlanesTargets = 0;              // PlanesFB's draw buffers: 2, or 1 with gpu2daffine 2
        GLuint ObjProgram = 0;
        GLint ObjWLoc = -1, ObjWideOffsetLoc = -1;
        std::array<Shadow2DProgram, Shadow2DPrograms> Comp {};
        bool Failed = false;

        std::vector<u32> State;             // the blocks as uploaded, 384 lines
        std::vector<float> Quads;           // the row runs' triangles
        std::vector<float> AffineQuads;     // the affine composite's, a quad per AffineRuns entry
        std::vector<AffineRun> AffineRuns;
        int DrawnLines = 0;
        int HiresLines = 0;                 // of them, the lines with BGs sampled at sub-pixels
        int AffineDebug = 0;                // the recorder's, for the frame

        // the GPU2D log, Shadow2DRecorder::Logging only
        s64 LogStartNs = 0;
        u32 LogFrames = 0;
        std::array<u32, 32> LogReasons {};
        u64 LogUploadBytes = 0;
        u64 LogInstances = 0;
        u64 LogHiresLines = 0;
        u32 CheckFrames = 0, Checks = 0, CheckLines = 0, Mismatches = 0;
    };
    Shadow2DState Shadow {};

    int PrepareShadow2D(const GPU& gpu, int backbuf, bool hasFramebuffers, bool hiresDisplay, bool ctrlCopied) noexcept;
    bool PrepareShadow2DResources() noexcept;
    bool PrepareShadow2DProgram(int variant) noexcept;
    void UploadShadow2D(const GPU& gpu, Shadow2DRecorder& rec) noexcept;
    void RunShadow2DObj(const Shadow2DRecorder& rec) noexcept;
    void RunShadow2DPlanes(bool checked) noexcept;
    void BuildShadow2DQuads(bool planes) noexcept;
    void RunShadow2D(int backbuf) noexcept;
    void CheckShadow2D(const GPU& gpu, int backbuf) noexcept;
    void LogShadow2D(const GPU& gpu) noexcept;
    void FreeShadow2DTextures() noexcept;
    void FreeShadow2D() noexcept;

    GLuint CompVertexBufferID = 0;
    GLuint CompVertexArrayID = 0;

    struct CompVertex
    {
        std::array<float, 2> Position {};
        std::array<float, 2> Texcoord {};
    };
    // Quad vertices: 0-5 half 1 (bottom screen, top of clip space), 6-11 half 0, 12-23 the Comp1x whole-viewport quads.
    std::array<CompVertex, 2*3*2*2> CompVertices {};
    void SetupCompVertices(int margin, int shiftY) noexcept;

    GLuint CompScreenInputTex = 0;
    // The compositor's own output textures only exist while a buffer is drawn into without a frontend texture (6 MiB each at 4x).
    std::array<GLuint, 2> CompScreenOutputTex {};
    std::array<int, 2> OutputTexW {}, OutputTexH {};
    // Each framebuffer draws into the frontend's texture while OutputExternal is set, else into CompScreenOutputTex.
    std::array<bool, 2> OutputExternal {};
    std::array<GLuint, 2> CompScreenOutputFB {};

    void PrepareOutput(int buf) noexcept;

    // RenderFrame's parts, in its order
    // GPU::Comp1x: the plain halves drawn at 1x, or checked against the full draw with Comp1x 3; counts why for the log
    void PickComp1x(const GPU& gpu, int backbuf, bool hasFramebuffers, bool wingHold, bool hiresDisplay,
                    bool ctrlCopied, int filterPasses, bool capped, int shadowLines, int drawHalves,
                    const SmallHalfDraw& smallDraw, int& halvesAt1x, int& checkHalves) noexcept;
    // the main draw's program (capped, filtered, middle only or wide) with its uniforms; returns its weather switch or -1
    GLint BindMainProgram(const GPU& gpu, bool capped, int filterPasses, bool hiresDisplay,
                          const Down3DProgram& capProgram, const Filter2DProgram& filterComp) noexcept;
    // the main draw's texture units and the frame's planes and control words; leaves unit 0 active with the input bound
    void UploadFrameInputs(const GPU& gpu, int backbuf, bool hasFramebuffers, bool hiresDisplay, bool ctrlCopied,
                           int filterPasses, int shadowLines, int drawHalves, GLint weatherLoc) noexcept;
};

// The view width a renderer uses: the native width when the asked width does not fit its targets or the compositor cannot prepare it.
inline int ResolveWideViewWidth(int width, bool fits, GLCompositor& compositor) noexcept
{
    if (width == WideMelon::NativeWidth || !fits || !compositor.PrepareWide())
        return WideMelon::NativeWidth;
    return width;
}

}
