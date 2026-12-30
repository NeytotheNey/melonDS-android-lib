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

#ifndef GPU3D_COMPUTE
#define GPU3D_COMPUTE

#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <vector>

#include "types.h"

#include "GPU3D.h"
#include "GPU3D_Adaptive.h"
#include "WideMelon.h"

#include "OpenGLSupport.h"
#include "GPU_OpenGL.h"
#include "GPU_Pace.h"

#include "GPU3D_TexcacheOpenGL.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_ComputeRooms.h"
#include "GPU3D_GLStats.h"
#include "GPU3D_CaptureReadback.h"
#include "GPU3D_Hash3D.h"

#include "NonStupidBitfield.h"

namespace melonDS
{

// computefuse's programs while a worker thread builds them (GPU3D_Compute_Fuse.cpp)
struct FuseBuildJob;

class ComputeRenderer : public Renderer3D
{
public:
    static std::unique_ptr<ComputeRenderer> New();
    ~ComputeRenderer() override;

    void Reset(GPU& gpu) override;

    // gpu: its SporkGL, fused pass and wide list switches, which new targets and their first batch go by
    void SetRenderSettings(const GPU& gpu, int scale, bool highResolutionCoordinates);
    // The scale in use, below the requested one when that does not fit the GPU (FitScale).
    [[nodiscard]] int GetScaleFactor() const noexcept { return ScaleFactor; }
    // GPU::OutputCap: same as GLRenderer's (see GPU3D_OpenGL.h)
    void SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept;
    [[nodiscard]] int GetOutputScale() const noexcept { return CurGLCompositor.GetScaleFactor(); }
    // dithers the polygons' interpolated vertex colors to 6 bits instead of dropping the low bits
    // (see the Rasterise shader). not something the DS does, so it's off by default
    void SetColorDither(bool dither) noexcept;

    // WideMelon: same rules as GLRenderer's; targets round up to coarse tiles, and only 256 to wide or back recompiles the shaders.
    void SetViewWidth(int width) noexcept;
    [[nodiscard]] int GetViewWidth() const noexcept override { return ViewWidth; }
    [[nodiscard]] int GetOutputWidth() const noexcept override { return TargetWidth; }
    // The vertical margin (camera stage 2) follows GLRenderer's rules.
    void SetViewMargin(int margin) noexcept;
    [[nodiscard]] int GetViewMargin() const noexcept override { return ViewMargin; }
    [[nodiscard]] int GetOutputMargin() const noexcept override { return TargetMargin; }
    // The view off center by GLRenderer's rules; a new shift keeps the targets and the shaders.
    void SetViewShift(int x, int y) noexcept;
    [[nodiscard]] int GetViewShiftX() const noexcept override { return ViewShiftX; }
    [[nodiscard]] int GetViewShiftY() const noexcept override { return ViewShiftY; }
    [[nodiscard]] int GetOutputShiftX() const noexcept override { return TargetShiftX; }
    [[nodiscard]] int GetOutputShiftY() const noexcept override { return TargetShiftY; }
    // Whether targets of this view fit the GPU at the scale in use, so it keeps its size.
    [[nodiscard]] bool FitsView(int width, int margin) const noexcept
    {
        return ScaleFactor > 0 && TargetFits(width, ScaleFactor) && MarginFits(width, margin, ScaleFactor);
    }
    [[nodiscard]] bool RunsHiresCapture(int debug) const noexcept override { return CurGLCompositor.RunsHiresCapture(debug); }
    void SavestateLoaded() override;

    void VCount144(GPU& gpu) override;

    void RenderFrame(GPU& gpu) override;
    u32* GetLine(int line) override;

    void SetupAccelFrame() override;
    void PrepareCaptureFrame() override;
    void FlushCommands() override;
    bool FlushAfterCaptureBlit() const override { return true; }
    [[nodiscard]] bool CanDrawReplayedScene() const noexcept override { return true; }

    [[nodiscard]] bool SupportsBlitAfterRender() const noexcept override { return true; }
    bool KeepFrameForBlit(const GPU& gpu) override;
    void PrepareEarlyCaptureFrame() override;
    bool TakeEarlyCaptureFrame(bool use) override;

    void SetOutputTexture(int buffer, u32 texture) override;
    void BindOutputTexture(int buffer) override;
    bool TakeOutputLayout(int buffer, OutputLayout& layout) override { return CurGLCompositor.TakeOutputLayout(buffer, layout); }

    void Blit(const GPU& gpu) override;
    void Stop(const GPU& gpu) override;

#ifdef MELONADE_DEBUG_TOOLS
    void BeginGPUTimer(int pass) final { if (Stats) Stats->Begin(pass); }
    void EndGPUTimer() final { if (Stats) Stats->End(); }
    void QueueHash3D(GPU& gpu, u32 frame) final;
    void QueueHash3DFull(GPU& gpu, u32 frame) final;
#endif
    [[nodiscard]] bool NeedsCaptureRedraw() const noexcept override { return PaceStale; }
    void RedrawSkippedFrame(GPU& gpu) override;

    bool NeedsShaderCompile() override { return ShaderStepIdx < ShaderStepCount(); }
    void ShaderCompileStep(int& current, int& count) override;
private:
    ComputeRenderer(GLCompositor&& compositor);

    GLuint ShaderInterpXSpans[2] {};
    GLuint ShaderBinCombined {};
    GLuint ShaderDepthBlend[2] {};
    GLuint ShaderRasteriseNoTexture[2] {};
    GLuint ShaderRasteriseNoTextureToon[2] {};
    GLuint ShaderRasteriseNoTextureHighlight[2] {};
    GLuint ShaderRasteriseUseTextureDecal[2] {};
    GLuint ShaderRasteriseUseTextureModulate[2] {};
    GLuint ShaderRasteriseUseTextureToon[2] {};
    GLuint ShaderRasteriseUseTextureHighlight[2] {};
    GLuint ShaderRasteriseShadowMask[2] {};
    GLuint ShaderClearCoarseBinMask {};
    GLuint ShaderClearIndirectWorkCount {};
    GLuint ShaderCalculateWorkListOffset {};
    GLuint ShaderSortWork {};
    GLuint ShaderFinalPass[8] {};

    GLuint YSpanIndicesTextureMemory {};
    GLuint YSpanIndicesTexture {};
    GLuint YSpanSetupMemory {};
    GLuint XSpanSetupMemory {};
    GLuint BinResultMemory {};
    GLuint RenderPolygonMemory {};
    GLuint WorkDescMemory {};

    enum
    {
        tilememoryLayer_Color,
        tilememoryLayer_Depth,
        tilememoryLayer_Attr,
        tilememoryLayer_Num,
    };

    GLuint TileMemory[tilememoryLayer_Num] {};
    // Tile layers the shaders use: 2 with PackAttr (default), 1 with OneTileBuffer, else 3; TileLayersAlloc have storage.
    int TileLayers = 2;
    int TileLayersAlloc = 0;
    GLuint FinalTileMemory {};

    u32 DummyLine[256] = {};

    struct SpanSetupY
    {
        // Attributes
        s32 Z0, Z1, W0, W1;
        s32 ColorR0, ColorG0, ColorB0;
        s32 ColorR1, ColorG1, ColorB1;
        s32 TexcoordU0, TexcoordV0;
        s32 TexcoordU1, TexcoordV1;

        // Interpolator
        s32 I0, I1;
        s32 Linear;
        s32 IRecip;
        s32 W0n, W0d, W1d;

        // Slope
        s32 Increment;

        s32 X0, X1, Y0, Y1;
        s32 XMin, XMax;
        s32 DxInitial;

        s32 XCovIncr;
        u32 IsDummy;
    };
    struct SpanSetupX
    {
        s32 X0, X1;

        s32 EdgeLenL, EdgeLenR, EdgeCovL, EdgeCovR;

        s32 XRecip;

        u32 Flags;

        s32 Z0, Z1, W0, W1;
        s32 ColorR0, ColorG0, ColorB0;
        s32 ColorR1, ColorG1, ColorB1;
        s32 TexcoordU0, TexcoordV0;
        s32 TexcoordU1, TexcoordV1;

        s32 CovLInitial, CovRInitial;
    };
    struct SetupIndices
    {
        u16 PolyIdx, SpanIdxL, SpanIdxR, Y;
    };
    struct RenderPolygon
    {
        u32 FirstXSpan;
        s32 YTop, YBot;

        s32 XMin, XMax;
        s32 XMinY, XMaxY;

        u32 Variant;
        u32 Attr;

        float TextureLayer;
    };
    static_assert(sizeof(RenderPolygon) == 10 * 4, "SporkVertex reads a polygon as 10 words");

    int TileSize {};
    // ComputeTileSize as of the last RenderFrame, the thread cap per work group, and whether the fallback was logged.
    int ForcedTileSize = 0;
    int MaxGroupThreads = 0;
    bool TileFallbackLogged = false;
    int TileSizeFor(int width, int margin, int scale, int forced) const noexcept;
    // ComputeOpt as of the last RenderFrame, starting at GPU's default 0xDF so only a changed switch compiles twice.
    static constexpr int ComputeOpt_Small = 1 << 3;
    static constexpr int ComputeOpt_TexSkip = 1 << 4;
    // A swap with the last swap's scene and registers counts as an identical frame.
    static constexpr int ComputeOpt_SwapSkip = 1 << 5;
    // Pacing can leave a render out with HalfCamera on while it has no in-between frames to make.
    static constexpr int ComputeOpt_HalfCamPace = 1 << 6;
    // Rasterise packs a pixel's attributes into its color's free bits, so there is no attribute layer.
    static constexpr int ComputeOpt_PackAttr = 1 << 7;
    // With PackAttr, color and depth share one buffer when it fits a storage block; off by default.
    static constexpr int ComputeOpt_OneTileBuffer = 1 << 8;
    // Bits that are plain shader defines; bits 7 and 8 act through the tile memory layout (TileLayersFor).
    static constexpr int ComputeOpt_Shaders = 0xF;
    static constexpr int ComputeOpt_All = 0x1FF;
    int OptMask = ComputeOpt_All & ~(ComputeOpt_SwapSkip | ComputeOpt_OneTileBuffer);
    // how many tile memory buffers those bits give at the current tile size and MaxWorkTiles
    int TileLayersFor(int optMask) const noexcept;
    static constexpr int CoarseTileCountX = 8;
    int CoarseTileCountY {};
    int CoarseTileArea {};
    int CoarseTileW {};
    int CoarseTileH {};
    int ClearCoarseBinMaskLocalSize {};

    // Polygons a frame can have: PolygonRAMSize, or WideMelon's wide list on a wide target; a shader define.
    int MaxPolygons = NativePolygonRAMSize;
    // whether a wide target gets the wide list's programs and buffers, as WantsWideList last said
    bool WideList = false;
    // On with WidePolys, before the first scene that has the wide list, so a start or a wide switch builds the programs once.
    // The latched scene's keeps it on for one built, or loaded from a state, with the wide list after WidePolys went off.
    [[nodiscard]] static bool WantsWideList(const GPU& gpu) noexcept { return gpu.WidePolys || gpu.GPU3D.RenderWideList; }
    [[nodiscard]] static int MaxPolygonsFor(int targetWidth, bool wideList) noexcept
    {
        return (targetWidth != WideMelon::NativeWidth && wideList) ? (int)PolygonRAMSize : (int)NativePolygonRAMSize;
    }
    [[nodiscard]] int PolyIdxBits() const noexcept { return MaxPolygons == (int)PolygonRAMSize ? 12 : 11; }
    // the most work tiles the WorkDescs can count past the polygon index, and SortWork dispatch
    [[nodiscard]] static s64 WorkTileLimitFor(int maxPolygons) noexcept { return maxPolygons == (int)PolygonRAMSize ? (1 << 20) : 65535 * 32; }
    [[nodiscard]] s64 WorkTileLimit() const noexcept { return WorkTileLimitFor(MaxPolygons); }
    int BinStride = NativePolygonRAMSize/32;
    int CoarseBinStride = NativePolygonRAMSize/32/32;

    static constexpr int MaxVariants = 256;

    static constexpr int UniformIdxCurVariant = 0;
    static constexpr int UniformIdxTextureSize = 1;
    static constexpr int UniformIdxColorDither = 2;

    static constexpr int MaxFullscreenLayers = 16;

    struct BinResultHeader
    {
        u32 VariantWorkCount[MaxVariants*4];
        u32 SortedWorkOffset[MaxVariants];
        // Real work count per variant; .y and .z split the rasterise dispatch under 65535 groups.
        u32 VariantWorkRealCount[MaxVariants];

        u32 SortWorkWorkCount[4];
    };

    // Y-span setup limit: 2 * VertexRAMSize for the wide list, else 2 * NativeVertexRAMSize.
    static const int MaxYSpanSetups = VertexRAMSize*2;
    int YSpanSetupLimit = NativeVertexRAMSize*2;
    int YSpanSetupCapacity = NativeVertexRAMSize*2, RenderPolygonCapacity = NativePolygonRAMSize;
    std::vector<SetupIndices> YSpanIndices;
    SpanSetupY YSpanSetups[MaxYSpanSetups];
    RenderPolygon RenderPolygons[PolygonRAMSize];

    TexcacheOpenGL Texcache;

    // A render's texture and blend mode combination, per Rasterise dispatch or SporkGL draw run.
    struct Variant
    {
        GLuint Texture, Sampler;
        u16 Width, Height;
        u8 BlendMode;

        bool operator==(const Variant& other)
        {
            return Texture == other.Texture && Sampler == other.Sampler && BlendMode == other.BlendMode;
        }
    };

    // What SetupPolygons leaves for the rest of a render: the polygons, spans and variants it set up and their tile bounds.
    struct PolygonSetup
    {
        int NumPolygons = 0;
        int NumYSpans = 0;
        int NumSetupIndices = 0;
        u32 NumVariants = 0;
        u32 TotalTileBound = 0;
        Variant Variants[MaxVariants];
        // Upper bound of tiles each variant's polygons could bin to, from bounding boxes; sizes the work groups.
        u32 VariantTileBound[MaxVariants];
    };

    struct MetaUniform
    {
        u32 NumPolygons;
        u32 NumVariants;

        u32 AlphaRef;
        u32 DispCnt;

        u32 ToonTable[4*34];

        u32 ClearColor, ClearDepth, ClearAttr;

        u32 FogOffset, FogShift, FogColor;

        s32 ClearBitmapOffset[2];

        // read by a wide target's programs only
        s32 WideSize[4], WideOutput[4];
    };
    // std140: the ivec2 needs 8 byte alignment and the ivec4s 16, which what comes before them already gives
    static_assert(offsetof(MetaUniform, ClearBitmapOffset) == 584 && offsetof(MetaUniform, WideSize) == 592 && sizeof(MetaUniform) == 624,
        "MetaUniform must match the std140 layout of the shader's MetaUniform block");
    GLuint MetaUniformMemory {};

    GLuint Samplers[9] {};

    // 3D clear bitmap (DISP3DCNT bit 14): slots 2 and 3 converted to R32UI textures, [0] color, [1] depth24 | fog<<24.
    GLuint ClearBitmapTex[2] = {};
    u32 ClearBitmap[2][256*256];
    u8 ClearBitmapDirty = 0x3;

    GLuint Framebuffer = 0;
    // The image the line-215 render replaced, still read by the Blit, and the spare the next render writes.
    GLuint KeptFramebuffer {}, SpareFramebuffer {};
    // set by KeepFrameForBlit for the next RenderFrame, which clears it
    bool KeepRequested = false;
    GLuint LowResFramebuffer {};
    CaptureReadback Readback;
    GLuint CaptureFrameBuffer {};
    // resolved capture spin budget in µs, 0 on Tegra when GPU::CaptureSpinUs is -1
    int CaptureSpinUs = 0;
    // The early readback is still what line 0 would read; anything drawing into the low-res image clears it.
    bool EarlyCapture = false;
#ifdef MELONADE_DEBUG_TOOLS
    // when RenderFrame last started (ns), for the capture stats
    s64 RenderFrameStartNs = 0;
    // COMPTIME and COMPPEAK stats; null while off, so nothing here makes GL calls.
    std::unique_ptr<ComputeStats> Stats;
    void UpdateStats(const GPU& gpu);
    // HASH3D (GPU::Hash3DLogging), made at the first frame it's on
    std::unique_ptr<Hash3DReadback> Hash3D;
    // HASH3DF ring, remade on image resize and dropped when the switch is off; a failed ring turns it off.
    std::unique_ptr<Hash3DReadback> Hash3DFull;
    bool Hash3DFullOn = false;
    bool Hash3DFullFailed = false;
    // COMPDEPTH: DepthBlend gets counters while DepthStatsOn; it stays off once a driver cannot.
    bool DepthStatsOn = false;
    bool DepthStatsFailed = false;
    std::unique_ptr<ComputeDepthCounter> DepthCounter;
    void UpdateDepthStats(const GPU& gpu);

    // COMPSLOW line: RenderFrame CPU time by phase for frames over 30 ms.
    struct SlowPhases
    {
        s64 Pace, Resize, Warm, Texcache, ClearBitmap, Setup, TexGet, Grow, Upload, Bin, Rast, Final, End;
    };
    SlowPhases Slow {};
    s64 SlowLast = 0;
    int SlowFirsts = 0;
    std::vector<GLuint> DispatchedPrograms;
    void SlowLap(s64& phase) noexcept;
    void NoteProgram(GLuint program);
    void LogSlow(int numPolygons, u32 numVariants, u32 tileBound, int setupIndices) noexcept;
#endif

    // ComputeWarm writes every work buffer byte once so the driver commits pages before the first heavy render.
    bool WarmEnabled = true;
    bool WarmPending = false;
    // the program that writes the zeros, compiled with the batch (CompileShaderStep) or at Warm
    GLuint ShaderWarmZero = 0;
    bool WarmZeroFailed = false;
    bool WarmZeroReady(OpenGL::ShaderCacheStats* cache);
    u64 ZeroBuffer(GLuint buffer) noexcept;
    double TouchBuffers(const std::vector<GLuint>& buffers, u64& bytes) noexcept;
    void Warm();
    // the ones ResizeTargets gave new storage
    std::vector<GLuint> WarmBuffers;
    // glUseProgram, which debug builds also count for COMPSLOW
    void UseProgram(GLuint program)
    {
        glUseProgram(program);
#ifdef MELONADE_DEBUG_TOOLS
        NoteProgram(program);
#endif
    }

    u32 FramebufferCPU[256*192];

    int ScreenWidth {}, ScreenHeight {};
    int TilesPerLine {}, TileLines {};
    int ScaleFactor = -1;
    // GPU::OutputCap: the need SetOutputNeed last worked out, which ResizeTargets caps the output by
    int OutputNeed = 0;
    // and whether it may cap at a ratio that isn't whole (GPU::OutputCap bit 2, GLCompositor::OutputAnyRatio)
    bool OutputAnyRatio = false;
    int MaxWorkTiles {};
    // Room the work buffers have now (tile layers, X spans); grows before frames that need more, 0 if failed.
    int WorkTileRoom {};
    int XSpanRoom {};
    // ComputeGrow, ComputeRooms, and the cart's game code and header CRC, the key for remembered rooms.
    bool UseRooms = false;
    u32 RoomGameCode = 0;
    u32 RoomHeaderCRC = 0;
    // Reset saw another cart while the rooms were set up for the last one's key, until ResizeTargets
    bool RoomsKeyChanged = false;
    ComputeWorkRooms::Key RoomKey() const noexcept;
    void ShrinkWorkBuffers() noexcept;
    void ShrinkTileMemory() noexcept;
    // Compute's own work buffers; in SporkGL mode they stay at 4 bytes until a Compute pass allocates them.
    bool ComputeWorkAlloc = false;
    bool ComputeWorkFreeAsked = false;
    // The tile memory room remembered for these targets, 0 for none, raised by grows.
    int RememberedWorkTiles = 0;
    struct ComputeWorkSizes
    {
        s64 FinalTile, BinResult, WorkDesc;
    };
    // the storage they have, which can be of an earlier, bigger size of the targets
    ComputeWorkSizes ComputeWorkRoom {};
    ComputeWorkSizes ComputeWorkBytes() const noexcept;
    [[nodiscard]] s64 TileLayerBytes(int workTiles) const noexcept
    {
        return (s64)(TileLayers == 1 ? 8 : 4)*TileSize*TileSize*workTiles;
    }
    [[nodiscard]] bool DefersComputeWork() const noexcept { return SporkWanted != 0 && !SporkFailed; }
    bool AllocComputeBuffers(bool checked);
    void AllocStartTileMemory();
    void AllocComputeWork();
    void FreeComputeWork() noexcept;
    // Grows left out after a failure, and the last count, which doubles on each failure in a row.
    int GrowRetryIn = 0;
    int GrowRetryWait = 0;
    // The same retry back-off for AllocComputeWork.
    int AllocRetryIn = 0;
    int AllocRetryWait = 0;
    bool HiresCoordinates {};
    // Draw the next frame even if it is the same: new Framebuffer, setting change, reset, or a failed grow.
    bool ForceRender = true;
    // The texture cache was emptied and nothing drawn since; for ComputeOpt_TexSkip.
    bool TexcacheEmptied = false;

    // COMPWHY log, zeroed each line: why RenderFrame drew; Sole counts renders with only that cause.
    enum
    {
        Why_Flush, Why_Regs, Why_HalfCam, Why_Other, Why_TexInval, Why_TexDirty, Why_ClearBitmap,
        Why_Force, Why_Stale, Why_Count
    };
    struct
    {
        s64 StartNs = 0;
        u32 Frames = 0, Extra = 0, Renders = 0, Same = 0, Paced = 0, TexSaved = 0, SwapSaved = 0;
        u32 FlushSame = 0, Captured = 0;
        u32 Cause[Why_Count] {}, Sole[Why_Count] {};
    } WhyLog;
    // GPU3D::MidScenesSame as of the last COMPWHY line
    u32 WhyMidSameSeen = 0;
    void LogWhy(const GPU& gpu) noexcept;

    bool ColorDither = false;

    // Mali diagnostics: ComputeBin, ComputeSSBO defines and ComputeCheck's readback state.
    int BinMode = 0;
    bool SetupSSBO = false;
    int CalcMode = 0;
    // GPU::ComputeFlat as compiled: starts at GPU's default, so only the switch compiles twice
    int FlatMode = 1;
    // PreciseZ is what programs compile for; PreciseZWanted is the setting, and a change recompiles.
    bool PreciseZ = false;
    bool PreciseZWanted = false;
    GLint MaxTexBufferSize = 0;
    GLuint ShaderCheckSetup = 0;
    bool CheckSetupFailed = false;
    GLuint CheckScratch = 0;
    GLsizeiptr CheckScratchSize = 0;
    u32 CheckRenders = 0;
    void RunCheck(int numPolygons, u32 numVariants, int numSetupIndices, u32 totalTileBound);

    // ComputePace fences for unfinished renders, flushed when they are made, so none goes stale.
    PaceFenceQueue PaceFences;
    // The last render was left out, so the image is older than the scene and the next render is not skipped.
    bool PaceStale = false;
    bool PaceRedraw = false;
    s64 PaceRenderNs = 0;
    // line 0 read the 3D back for a display capture since the last render at line 215
    bool CapturedSinceRender = false;
    // GPU::Adaptive3D: which changed scenes are drawn, with CanSkipForPace as its guards
    AdaptiveCadence Cadence;
    // the COMPPACE log, zeroed with every line
    struct
    {
        s64 StartNs = 0, WaitNs = 0;
        u32 Renders = 0, Skipped = 0, Kept = 0, Redraws = 0, Waits = 0, Timeouts = 0;
        int MaxPending = 0;
    } PaceLog;

    void ResetPace() noexcept;
    void UpdatePace(const GPU& gpu) noexcept;
    void WaitForPace() noexcept;
    bool CanSkipForPace(const GPU& gpu, bool keep, bool captured) const noexcept;
    u32 AdaptiveSkipWhy(const GPU& gpu, bool keep, bool captured) const noexcept;

    int RequestedViewWidth = 256;
    int ViewWidth = 256;
    int TargetWidth = 256;
    int MaxTargetWidth {};
    // As in GLRenderer: the compositor's (384+2) x scale rows plus twice the margin must fit.
    int MaxTargetHeight {};
    s64 MaxBufferSize {};
    // The margin as in GLRenderer, and the 3D image's real height in pixels.
    int RequestedViewMargin = 0;
    int ViewMargin = 0;
    int TargetMargin = 0;
    int OutputHeight = 0;
    // The shift as in GLRenderer: asked for, what new geometry gets, and the targets'.
    int RequestedViewShiftX = 0, RequestedViewShiftY = 0;
    int ViewShiftX = 0, ViewShiftY = 0;
    int TargetShiftX = 0, TargetShiftY = 0;
    // the view of the polygons the last render was asked for
    WideMelon::ViewPlace DrawnView {};
    // the target's columns left of DS column 0 and rows above line 0
    [[nodiscard]] int TargetLeft() const noexcept { return (TargetWidth - WideMelon::NativeWidth) / 2 + TargetShiftX; }
    [[nodiscard]] int TargetTop() const noexcept { return TargetMargin + TargetShiftY; }

    // Per frame, as in GLRenderer: wide view flags and the shift when the two widths differ.
    bool WideFrame {};
    s32 WideXAdjust {};
    bool WideFrameY {};
    s32 WideYAdjust {};

    GLCompositor CurGLCompositor;

    int ShaderStepIdx = 0;
    // GPU::ShaderCache, from Reset
    bool UseShaderCache = true;
    // Program cache stats for the batch in progress, for its save and the COMPSHADER line.
    OpenGL::ShaderCacheStats ShaderBatch {};
    s64 ShaderBatchNs = 0;

    // What the programs are built for besides their own defines; a wide target's size isn't part of it (WideSizes in the shaders).
    using ProgramConfig = std::array<int, 11>;
    ProgramConfig BuiltFor {};

    bool CompileShaderStep(int step);
    // Compute programs of the batch in progress that didn't build (COMPFAIL, COMPSHADER's failed=).
    int BatchFailures = 0;
    // the 33 programs that are 0 after the last batch; while one is, RenderFrame draws nothing
    int MissingPrograms = 0;
    bool MissingLogged = false;
    [[nodiscard]] int CountMissingPrograms() const noexcept;
    // Clears the 3D image and the low res one a capture reads to transparent black while a program is missing.
    void ClearImages() noexcept;
    void DeleteShaders();

    bool TargetFits(int width, int scale) const noexcept;
    bool BuffersFit(int width, int margin, int scale) const noexcept;
    bool MarginFits(int width, int margin, int scale) const noexcept;
    int ResolveViewMargin(int margin, int width, int scale) noexcept;
    bool ScaleFits(int scale) const noexcept;
    int FitScale(int scale) const noexcept;
    int ResolveViewWidth(int width, int scale) noexcept;
    void ResolveViewShift() noexcept;
    void ResizeTargets(int scale, bool highResolutionCoordinates, const WideMelon::ViewPlace& target);
    bool AllocTileMemory(int workTiles);
    bool AllocXSpans(int spans);
    void GrowWorkBuffers(u32 workTiles, u32 spans);
    // TargetWidth and the rest
    [[nodiscard]] WideMelon::ViewPlace CurrentTarget() const noexcept { return {TargetWidth, TargetMargin, TargetShiftX, TargetShiftY}; }
    WideMelon::ViewPlace FrameTarget(const GPU& gpu) noexcept;
    void SetTargetShift(int x, int y) noexcept;
    void KeepFramebuffer() noexcept;
    void ReadBackCaptureFrame(CaptureReadback::Buffer& buffer) noexcept;
    [[nodiscard]] int ResolveCaptureSpinUs(int requested) const noexcept;
    void DropEarlyCapture() noexcept;
    s32 WideVertexX(s32 hiresx) const;
    s32 WideVertexY(s32 hiresy) const;

    void SetupAttrs(SpanSetupY* span, Polygon* poly, int from, int to);
    void SetupYSpan(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int from, int to, int side, s32 positions[10][2]);
    void SetupYSpanDummy(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int vertex, int side, s32 positions[10][2]);

    bool CompileShader(GLuint& shader, const std::string& source, const std::initializer_list<const char*>& defines);
    // the full source CompileShader hands the driver, with the debug dump and MELONADE_SHADER_BREAK; name for its logs
    std::string FullShaderSource(const std::string& source, const std::initializer_list<const char*>& defines, std::string& name);
#ifdef MELONADE_DEBUG_TOOLS
    // MELONADE_SHADER_DUMP: writes each program's source as it goes to the driver, for diffing builds (tools/shadercheck).
    void DumpShaderSource(const std::string& name, const std::string& source);
    // what a dump's name adds to the defines: the configuration the source depends on
    std::string ShaderConfigSuffix() const;
#endif
    std::string ShaderPrelude(const std::string& source, const char* const* defines, size_t numDefines, bool fetch,
        bool interpolatesZ, std::string& fileName, std::string& name) const;
    // RenderFrame's steps, in its order
    void ReadSwitchesAndResize(GPU& gpu, bool& keep);
    [[nodiscard]] bool DecideRender(GPU& gpu, bool keep, bool captured, u8& clrBitmapDirty);
    void UploadClearBitmap(GPU& gpu, u8 clrBitmapDirty);
    void SetupPolygons(GPU& gpu, PolygonSetup& setup);
    [[nodiscard]] bool EnsureWorkBuffers(const GPU& gpu, const PolygonSetup& setup, bool computePasses, bool fused);
    void UploadRenderInputs(int numPolygons, int numYSpans, int numSetupIndices);
    void FillMetaUniform(const GPU& gpu, int numPolygons, u32 numVariants, MetaUniform& meta) const;
    // The passes from the clears to DepthBlend plus the final pass; DrawCompute returns whether W-buffered.
    bool DrawCompute(GPU& gpu, int numPolygons, u32 numVariants, int numSetupIndices, int numYSpans,
        const Variant* variants, const u32* variantTileBound, u32 totalTileBound);
    void RunFinalPass(const GPU& gpu, bool spork);

    /* SporkGL is a mode of this renderer: the GPU rasteriser draws grown hulls, with Compute as the fallback. */
    // GPU::SporkGL as Reset and RenderFrame last saw it, 0 to 4
    int SporkWanted = 0;
    // the batch in progress has SporkGL's programs after Compute's 33, decided at its first step
    bool SporkBatch = false;
    // its programs and targets are made for the targets as they are
    bool SporkReady = false;
    // the session fallback happened (and was logged), cleared when GPU::SporkGL goes to 0
    bool SporkFailed = false;
    // GL_EXT_shader_framebuffer_fetch support and the fragment storage block count, from New.
    bool HasFramebufferFetch = false;
    GLint MaxFragmentSSBOs = 0;
    // GL_RENDERER names an Adreno GPU, from New: GPU::SporkBatchDraws -1 batches the draws there
    bool IsAdreno = false;
    // GL_RENDERER names a Tegra GPU, from New: GPU::CaptureSpinUs -1 resolves to 0 there
    bool IsTegra = false;
    // GPU::SporkBatchDraws as Reset last saw it
    int SporkBatchDrawsWanted = -1;
    // Whether programs were built for batched draws and why, for the SPORK line.
    bool SporkBatched = false;
    const char* SporkBatchWhy = "-";
    // GPU::SporkRowBin as Reset saw it and why the programs were built for it, for the SPORK line.
    int SporkRowBinWanted = -1;
    bool SporkRowBinned = false;
    const char* SporkRowBinWhy = "-";
    // Row bin ranges, a word per X span; they exist only while SporkRowBinned, so every use checks SporkReady too.
    GLuint ShaderSporkRowBin {};
    GLuint SporkRowBinTex {}, SporkRowBinBuffer {};
    static constexpr int SporkFirstBatchUnit = 3, SporkMaxBatchUnits = 8;
    // Per-Rasterise-program uniform locations are looked up, as Adreno's fetch can collide with explicit ones.
    enum
    {
        SporkKind_NoTexture, SporkKind_NoTextureToon, SporkKind_NoTextureHighlight, SporkKind_UseTextureDecal,
        SporkKind_UseTextureModulate, SporkKind_UseTextureToon, SporkKind_UseTextureHighlight, SporkKind_ShadowMask,
        SporkKind_Count
    };
    // Batch steps: a program per kind for Z and W, then the final pass variants; the last makes the targets.
    static constexpr int SporkSteps = SporkKind_Count * 2 + 8;
    GLuint ShaderSpork[SporkKind_Count][2] {};
    GLint SporkColorDitherLoc[SporkKind_Count][2] {};
    // the ColorDither each program has (a program keeps its uniforms), -1 after it was built
    int SporkColorDitherSet[SporkKind_Count][2] {};
    GLuint ShaderSporkFinal[8] {};
    // Targets: color, depth, attr as RG32UI, stencil (bits 0-1) and prevIsShadowMask (bit 2) as R32UI.
    GLuint SporkTex[4] {};
    GLuint SporkFramebuffer {};
    GLuint SporkVertexArray {}, SporkVertexBuffer {}, SporkIndexBuffer {};
    // Vertex shader reads: RenderPolygonMemory texture buffer and each variant's InvTextureSize.
    GLuint SporkPolygonTex {}, SporkVariantBuffer {};
    // Hull corners per polygon (at most 14) and their triangle indices for indexed GL_TRIANGLES.
    static constexpr int SporkMaxVertices = 14;
    // a polygon's most indices: 3 for each of its at most 12 triangles
    static constexpr int SporkMaxIndices = 3 * (SporkMaxVertices - 2);
    static_assert(PolygonRAMSize * SporkMaxVertices <= 65536, "a corner's number wouldn't fit in a u16 index");
    s32 SporkVertices[PolygonRAMSize * SporkMaxVertices * 3];
    u16 SporkIndices[PolygonRAMSize * SporkMaxIndices];
    u32 SporkFirstIndex[PolygonRAMSize + 1];
    // where each polygon's corners start in SporkVertices, and after the last polygon the count
    u32 SporkFirstVertex[PolygonRAMSize + 1];
    // Batched draws: each draw's first polygon and the count, and each polygon's texture unit.
    u16 SporkDrawFirst[PolygonRAMSize + 1];
    u8 SporkUnit[PolygonRAMSize];
    u32 SporkVertexCount = 0, SporkIndexCount = 0;
    // the setup loop's scaled positions of each polygon, which SetSporkGeometry reads after it
    s32 SporkPositions[PolygonRAMSize][10][2];
    // Check mode (SporkGL 2): the compare program, built at the first check, and its buffer.
    GLuint ShaderSporkCheck {};
    bool SporkCheckFailed = false;
    GLuint SporkCheckBuffer {};
    // renders SporkGL could draw, for GPU::SporkGL 3's every other one
    u32 SporkRenders = 0;
    // why a render was drawn with Compute's passes instead (SporkFallback)
    enum
    {
        SporkWhy_Draw, SporkWhy_Unavailable, SporkWhy_ClearBitmap, SporkWhy_Tiles, SporkWhy_Bin, SporkWhy_Check,
        SporkWhy_Forced, SporkWhy_Count
    };
    struct
    {
        s64 StartNs = 0;
        u32 Renders[SporkWhy_Count] {};
        u64 Draws = 0;
        u32 Allocs = 0;
        double AllocMs = 0;
        s64 SetupNs = 0, HullNs = 0, UploadNs = 0, DrawNs = 0, PaceNs = 0, CaptureNs = 0, RenderNs = 0;
        u64 Vertices = 0;
    } SporkLog;
    // debug only: SporkGL drew the last render, so GetLine's capture wait counts for it
    bool SporkLastDrawn = false;
    // Debug only: the SPORKMEM line is due after each ResizeTargets and SporkGL target make.
    bool SporkMemPending = false;
    // Check mode SPORKCHECK line: renders compared, mismatches per word, first mismatching pixel.
    struct
    {
        u32 Renders = 0, Mismatched = 0, ReadFailed = 0;
        u32 Words[6] {};
        s32 FirstX = -1, FirstY = -1;
    } SporkCheckLog;

    // Greg: SporkGL's per-frame sequencer (GPU3D_Compute_Spork.cpp)
    struct Greg
    {
        static void RunFrame(ComputeRenderer& r, GPU& gpu, int numPolygons, int numSetupIndices, int numYSpans,
            const Variant* variants, const MetaUniform& meta);
    };
    [[nodiscard]] int ShaderStepCount() const noexcept { return 33 + (SporkBatch ? SporkSteps : 0); }
    void UpdateSporkMode(const GPU& gpu) noexcept;
    void CompileSporkStep(int step);
    bool CompileSporkProgram(int step);
    bool UnbatchSporkPrograms(int step);
    bool CompileSporkFinal(int variant);
    bool MakeSporkTargets();
    void FailSpork(const char* why);
    void DeleteSporkPrograms() noexcept;
    void DeleteSporkObjects() noexcept;
    void SetSporkGeometry(int polygon, const Polygon& poly) noexcept;
    int SetSporkHull(int polygon, const Polygon& poly, const s32 (*positions)[2], s32 ytop, s32 ybot, s32* vertex) noexcept;
    int SporkFallback(const GPU& gpu, u32 totalTileBound) noexcept;
    void PickSporkRowBin();
    void DeleteSporkRowBin() noexcept;
    void RunSporkRowBin(int numSetupIndices) noexcept;
    void DrawSpork(int numPolygons, const Variant* variants, bool wbuffer, const MetaUniform& meta);
    static int SporkKindOf(u32 texture, u8 blendMode, bool highlight) noexcept;
    static bool SporkKindTextured(int kind) noexcept;
    int PlanSporkBatches(int numPolygons, const Variant* variants, bool highlight) noexcept;
    void DrawSporkBatches(int numDraws, const Variant* variants, bool wbuffer, bool highlight);
    void BindSporkTextures() noexcept;
    void CheckSpork(u32 dispCnt, u32 frame);
    void LogSpork() noexcept;
    void LogSporkMemory(const char* why, double allocMs) noexcept;

    /* computefuse: FusedTile runs Rasterise's body inside DepthBlend's walk. */
    // GPU::ComputeFuse as Reset and RenderFrame last saw it, -1 resolved by FuseAuto; off while SporkGL is on
    int FuseWanted = 0;
    // GPU::ComputeFuse -1 turns fused mode on for this GL_RENDERER (FuseAutoFor), from New
    bool FuseAuto = false;
    // 0 off, 1 fused, 2 check; switch values 3 and 7 are check mode too
    [[nodiscard]] int FuseMode() const noexcept { return SporkWanted == 0 ? ((FuseWanted & 3) == 3 ? 2 : (FuseWanted & 3)) : 0; }
    // mode 1 draws without tile memory: ResizeTargets doesn't allocate it, a fallback render grows it
    [[nodiscard]] bool FuseSkipsTileMemory() const noexcept { return FuseMode() == 1 && !FuseFailed; }
    // texture units FusedTile has, min(32, GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS), from New
    int FuseUnits = 0;
    GLint FuseOffsetAlign = 0;
    // FuseBin and FusedTile [wbuffer][highlight], each built through the program cache at the first render that needs it
    GLuint ShaderFuseBin {};
    GLuint ShaderFused[2][2] {};
    // the one build a worker runs (Android), until FuseFallback picks it up; renders needing its programs are drawn by Compute
    std::shared_ptr<FuseBuildJob> FuseJob;
    // a dropped job whose worker still runs (its thread holds the last reference); no other worker starts until it ends, so it outlives the renderer
    static inline std::weak_ptr<FuseBuildJob> AbandonedFuseJob;
    // a program didn't build: Compute draws until GPU::ComputeFuse goes to 0
    bool FuseFailed = false;
    // chunk state (4 B/px), check mode's ResultValue copy (24 B/px), each variant's uvec4 per chunk
    GLuint FuseStateBuffer {}, FuseCheckBuffer {}, FuseVariantBuffer {};
    s64 FuseStateBytes = 0, FuseCheckBytes = 0;
    // Chunks: unit cuts past 8 fall back; +4's cuts every 128 polygons add up to 32 more.
    static constexpr int MaxFuseUnitChunks = 8, FuseCutEvery = 128;
    static constexpr int MaxFuseChunks = MaxFuseUnitChunks + PolygonRAMSize / FuseCutEvery;
    int FuseChunks = 0;
    u16 FuseChunkFirst[MaxFuseChunks + 1] {};
    u8 FuseChunkUnits[MaxFuseChunks] {};
    GLuint FuseChunkPairs[MaxFuseChunks][32][2] {};
    u32 FuseVariantData[MaxFuseChunks][MaxVariants][4] {};
    // check mode: the compare program (built at the first check) and its output buffer
    GLuint ShaderFuseCheck {};
    bool FuseCheckFailed = false;
    GLuint FuseCheckOut {};
    enum
    {
        FuseWhy_Draw, FuseWhy_ClearBitmap, FuseWhy_Chunks, FuseWhy_Debug, FuseWhy_Unavailable, FuseWhy_Building, FuseWhy_Count
    };
    struct
    {
        s64 StartNs = 0;
        u32 Renders[FuseWhy_Count] {};
        // fused renders past Compute's work tile bound (totalTileBound > MaxWorkTiles), where its binning may drop polygons
        u32 Overbound = 0;
        u64 Chunks = 0;
        int MaxChunks = 0, MaxPairs = 0;
        u32 Kinds = 0;
    } FuseLog;
    struct
    {
        u32 Renders = 0, Mismatched = 0, ReadFailed = 0;
        // renders Compute's binning cut at MaxWorkTiles, and those of them that mismatched (expected, not in Mismatched)
        u32 Cut = 0, CutMismatched = 0;
        u32 Words[6] {};
        s32 FirstX = -1, FirstY = -1;
    } FuseCheckLog;
    void UpdateFuseMode(const GPU& gpu) noexcept;
    void BuildFusePrograms(bool wbuffer, bool highlight);
    void StartFuseBuild();
    void FinishFuseBuild(bool background);
    void DeleteFusePrograms() noexcept;
    // mode 1: 4 bytes in each tile memory buffer, so a fallback render never binds one without storage
    void StubTileMemory() noexcept;
    int FuseFallback(const GPU& gpu, u32 totalTileBound, int numPolygons, int numYSpans, u32 numVariants, const Variant* variants);
    // count: add the plan to the FUSE line (renders drawn fused)
    bool PlanFuseChunks(int numPolygons, u32 numVariants, const Variant* variants, bool highlight, bool count);
    bool DrawFused(GPU& gpu, int numPolygons, int numSetupIndices, int numYSpans);
    void RunFuseChunks(bool wbuffer, bool highlight, GLuint result);
    void CheckFused(const GPU& gpu, int numPolygons, int numYSpans, bool wbuffer);
    void LogFuse(bool now = false) noexcept;
};

}

#endif