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

#include "GPU3D_TexcacheOpenGL.h"
#include "GPU3D_ComputeStats.h"
#include "GPU3D_ComputeRooms.h"
#include "GPU3D_GLStats.h"
#include "GPU3D_Hash3D.h"

#include "NonStupidBitfield.h"

namespace melonDS
{

class ComputeRenderer : public Renderer3D
{
public:
    static std::unique_ptr<ComputeRenderer> New();
    ~ComputeRenderer() override;

    void Reset(GPU& gpu) override;

    // gpu: its SporkGL, which new targets and their first batch go by
    void SetRenderSettings(const GPU& gpu, int scale, bool highResolutionCoordinates);
    // the scale in use, which can be below the one asked for when that doesn't fit the GPU's
    // limits (see FitScale). the frontend sizes its textures by this
    [[nodiscard]] int GetScaleFactor() const noexcept { return ScaleFactor; }
    // GPU::OutputCap: same as GLRenderer's (see GPU3D_OpenGL.h)
    void SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept;
    [[nodiscard]] int GetOutputScale() const noexcept { return CurGLCompositor.GetScaleFactor(); }
    // dithers the polygons' interpolated vertex colors to 6 bits instead of dropping the low bits
    // (see the Rasterise shader). not something the DS does, so it's off by default
    void SetColorDither(bool dither) noexcept;

    // WideMelon: same rules as GLRenderer's (see GPU3D_OpenGL.h). the work buffers and shaders are
    // built for the width, so a change of GetOutputWidth recompiles every shader, at RenderFrame
    // (or with the next SetRenderSettings). the targets are rounded up to whole coarse tiles, and
    // only the first GetOutputWidth() x scale columns reach the compositor
    void SetViewWidth(int width) noexcept;
    [[nodiscard]] int GetViewWidth() const noexcept override { return ViewWidth; }
    [[nodiscard]] int GetOutputWidth() const noexcept override { return TargetWidth; }
    // and the vertical margin (camera stage 2), same rules as GLRenderer's. the internal height is
    // rounded up to whole coarse tiles like the width, and only the first (192 + 2 x GetOutputMargin())
    // x scale rows reach the compositor. a change recompiles the shaders like a width change
    void SetViewMargin(int margin) noexcept;
    [[nodiscard]] int GetViewMargin() const noexcept override { return ViewMargin; }
    [[nodiscard]] int GetOutputMargin() const noexcept override { return TargetMargin; }
    [[nodiscard]] bool RunsHiresCapture(int debug) const noexcept override { return CurGLCompositor.RunsHiresCapture(debug); }
    void SavestateLoaded() override;

    void VCount144(GPU& gpu) override;

    void RenderFrame(GPU& gpu) override;
    void RestartFrame(GPU& gpu) override;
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
    // how many of them the shaders use, set by ResizeTargets from GPU::ComputeOpt: 2 with the
    // attributes packed into the color layer (ComputeOpt_PackAttr, the default), 1 when that layer
    // holds the depth as well (ComputeOpt_OneTileBuffer), or all three as it was before those.
    // TileLayersAlloc is how many have storage. it starts at what OptMask's first value gives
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
    // GPU::ComputeTileSize as of the last RenderFrame (0, 8, 16 or 32), the most threads a work
    // group can have (a tile's worth rasterises it), and whether the fallback was logged
    int ForcedTileSize = 0;
    int MaxGroupThreads = 0;
    bool TileFallbackLogged = false;
    int TileSizeFor(int width, int margin, int scale, int forced) const noexcept;
    // GPU::ComputeOpt as of the last RenderFrame, which the shaders are compiled for. it starts at
    // GPU's default (0xDF), so only a changed debug switch compiles them twice, and the first
    // ResizeTargets already gives the tile memory the default's two layers
    static constexpr int ComputeOpt_Small = 1 << 3;
    static constexpr int ComputeOpt_TexSkip = 1 << 4;
    // a swap that brought the last swap's scene again, with the same registers, counts as an
    // identical frame (GPU3D::RenderSceneRepeated)
    static constexpr int ComputeOpt_SwapSkip = 1 << 5;
    // pacing can leave a render out with HalfCamera on, while it has no in-between frames to make
    // (HalfCamera::CanSkipRender)
    static constexpr int ComputeOpt_HalfCamPace = 1 << 6;
    // Rasterise puts a pixel's attributes in the bits its color leaves free, so the tile memory
    // has no attribute layer (Tilebuffers in the shaders)
    static constexpr int ComputeOpt_PackAttr = 1 << 7;
    // with ComputeOpt_PackAttr: color and depth share one buffer, where that fits a storage block.
    // off by default, and OptMask never has it without ComputeOpt_PackAttr
    static constexpr int ComputeOpt_OneTileBuffer = 1 << 8;
    // the bits that are defines in the shaders as they are. bits 7 and 8 are as well, but by the
    // tile memory layout they give (TileLayersFor), which is what a change of them is told by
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

    // the polygons a frame can have: PolygonRAMSize, WideMelon's wide list (GPU::WidePolys), on a wide
    // target when the latched scene was built into it (MaxPolygonsFor), else NativePolygonRAMSize as
    // before. a shader define, with the bits a WorkDesc keeps the polygon index in (PolyIdxBits), and
    // set by ResizeTargets
    int MaxPolygons = NativePolygonRAMSize;
    // GPU3D::RenderWideList as RenderFrame (or KeepFrameForBlit) last saw it
    bool WideList = false;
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
        // the real work count of each variant, VariantWorkCount's .y and .z hold the rasterise
        // dispatch split in two so neither goes past the 65535 work groups GL allows
        u32 VariantWorkRealCount[MaxVariants];

        u32 SortWorkWorkCount[4];
    };

    // two a vertex of the wide list, of which a frame has room for YSpanSetupLimit: 2 * VertexRAMSize
    // with MaxPolygons at PolygonRAMSize, else 2 * NativeVertexRAMSize, as before. the GPU's copy of them
    // and of RenderPolygons is sized by those (ResizeTargets)
    static const int MaxYSpanSetups = VertexRAMSize*2;
    int YSpanSetupLimit = NativeVertexRAMSize*2;
    int YSpanSetupCapacity = NativeVertexRAMSize*2, RenderPolygonCapacity = NativePolygonRAMSize;
    std::vector<SetupIndices> YSpanIndices;
    SpanSetupY YSpanSetups[MaxYSpanSetups];
    RenderPolygon RenderPolygons[PolygonRAMSize];

    TexcacheOpenGL Texcache;

    // a render's texture and blend mode combination, which a Rasterise dispatch (or a SporkGL draw
    // run) is made for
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
    };
    // std140: the ivec2 needs 8 byte alignment, which the 146 uints before it already give
    static_assert(offsetof(MetaUniform, ClearBitmapOffset) == 584 && sizeof(MetaUniform) == 592,
        "MetaUniform must match the std140 layout of the shader's MetaUniform block");
    GLuint MetaUniformMemory {};

    GLuint Samplers[9] {};

    // 3D clear bitmap (DISP3DCNT bit 14): texture slots 2 and 3 converted on the CPU into
    // R32UI textures, like upstream's compute renderer, read with texelFetch.
    // [0]: colour as the packed 6-bit RGB + 5-bit alpha the shaders use, [1]: depth24 | fog<<24.
    // ClearBitmapDirty accumulates the texcache's slot 2/3 bits until the mode is on
    GLuint ClearBitmapTex[2] = {};
    u32 ClearBitmap[2][256*256];
    u8 ClearBitmapDirty = 0x3;

    GLuint Framebuffer = 0;
    // GPU::BlitAfterReadback: the 3D image the render at line 215 replaced, which the Blit right
    // after it still reads (SetupAccelFrame binds it), and the image the render after that writes.
    // Framebuffer swaps with them, so with the switch on two images take turns. the spare is made
    // the first time a frame is kept and dropped by ResizeTargets
    GLuint KeptFramebuffer {}, SpareFramebuffer {};
    // set by KeepFrameForBlit for the next RenderFrame, which clears it
    bool KeepRequested = false;
    GLuint LowResFramebuffer {};
    // the buffer GetLine maps, and the early readback's (PrepareEarlyCaptureFrame), which swap
    // with their fences when line 0 takes it (TakeEarlyCaptureFrame)
    GLuint PixelBuffer {};
    GLuint EarlyPixelBuffer {};
    GLuint CaptureFrameBuffer {};
    // resolved capture spin budget in µs (0 on Tegra when GPU::CaptureSpinUs is -1; updated at
    // New, Reset and RenderFrame)
    int CaptureSpinUs = 0;
    // fences after the capture readback, polled before the map while CaptureSpinUs > 0
    GLsync CaptureFence = nullptr;
    GLsync EarlyCaptureFence = nullptr;
    // the early readback is in EarlyPixelBuffer and is still what line 0 would read back. cleared
    // (with its fence) by anything that draws into the low res image or replaces the state
    bool EarlyCapture = false;
#ifdef MELONADE_DEBUG_TOOLS
    // when RenderFrame last started (ns), for the capture stats
    s64 RenderFrameStartNs = 0;
    // the COMPTIME and COMPPEAK logs (GPU::ComputeTimers and ComputePeaks). null while both are
    // off, the default, and then nothing here makes a GL call for them
    std::unique_ptr<ComputeStats> Stats;
    void UpdateStats(const GPU& gpu);
    // HASH3D (GPU::Hash3DLogging), made at the first frame it's on
    std::unique_ptr<Hash3DReadback> Hash3D;
    // HASH3DF (GPU::Hash3DFullLogging), made again when the image's size changes, and dropped by
    // ResizeTargets while the switch is off (Hash3DFullOn, from RenderFrame). a ring whose storage
    // couldn't be had turns it off for the renderer's life
    std::unique_ptr<Hash3DReadback> Hash3DFull;
    bool Hash3DFullOn = false;
    bool Hash3DFullFailed = false;
    // COMPDEPTH (GPU::ComputeDepthStats): DepthBlend is built with its counters while DepthStatsOn,
    // set at RenderFrame from the switch (once it's off on a driver that can't, it stays off)
    bool DepthStatsOn = false;
    bool DepthStatsFailed = false;
    std::unique_ptr<ComputeDepthCounter> DepthCounter;
    void UpdateDepthStats(const GPU& gpu);

    // the COMPSLOW line: RenderFrame's CPU time by phase, logged for a frame over 30 ms, with how
    // many programs it was the first to dispatch since they were compiled (DispatchedPrograms)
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

    // GPU::ComputeWarm, from Reset: at the first RenderFrame after the targets were set up, every
    // byte of the work buffers is written once on the GPU (Warm), and a grow writes the grown
    // ones, so the driver commits their pages there and not in the middle of a game's first heavy
    // render. debug builds wait for it and log COMPWARM and COMPGROW's touch
    bool WarmEnabled = true;
    bool WarmPending = false;
    // the program that writes the zeros, compiled with the batch (CompileShaderStep) or at Warm
    GLuint ShaderWarmZero = 0;
    bool WarmZeroFailed = false;
    bool WarmZeroReady(OpenGL::ShaderCacheStats* cache);
    u64 ZeroBuffer(GLuint buffer) noexcept;
    double TouchBuffers(std::initializer_list<GLuint> buffers, u64& bytes) noexcept;
    void Warm();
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
    // the room the work buffers have now, which TargetFits and the shaders don't know about: the
    // tile memory layers in work tiles (MaxWorkTiles at most), the X spans and their setup indices
    // in spans (YSpanIndices.size() at most). ResizeTargets starts them small and GrowWorkBuffers
    // makes them bigger before a frame that could need more (GPU::ComputeGrow). an allocation
    // that failed leaves 0, and a frame that needs more than there is isn't drawn
    int WorkTileRoom {};
    int XSpanRoom {};
    // GPU::ComputeGrow and GPU::ComputeRooms, and the cart's game code and header CRC (0 for none),
    // from Reset: what the rooms remembered for this game are found by (ComputeWorkRooms)
    bool UseRooms = false;
    u32 RoomGameCode = 0;
    u32 RoomHeaderCRC = 0;
    // Reset saw another cart while the rooms were set up for the last one's key, until ResizeTargets
    bool RoomsKeyChanged = false;
    ComputeWorkRooms::Key RoomKey() const noexcept;
    void ShrinkWorkBuffers() noexcept;
    void ShrinkTileMemory() noexcept;
    // Compute's work buffers, which only its passes use: the tile memory layers (WorkTileRoom), and
    // the final tile memory, the bin results and the work descriptions, which have their storage
    // while ComputeWorkAlloc is set. in Compute mode ResizeTargets sets it whether or not they got
    // the storage, as before SporkGL. in SporkGL mode (DefersComputeWork) ResizeTargets leaves them
    // at 4 bytes, and the first render Compute's passes draw allocates them (AllocComputeWork).
    // they stay until the next ResizeTargets, or until SporkGL is turned on again (ComputeWorkFreeAsked)
    bool ComputeWorkAlloc = false;
    bool ComputeWorkFreeAsked = false;
    // the tile memory's room remembered for these targets, 0 for none, which AllocComputeWork starts
    // at as ResizeTargets does: what ResizeTargets found, raised by the grows since (GrowWorkBuffers)
    int RememberedWorkTiles = 0;
    struct ComputeWorkSizes
    {
        s64 FinalTile, BinResult, WorkDesc;
    };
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
    // after a grow that failed, how many more grows are left out (GrowRetryIn), and how many
    // were left out last time, which doubles with every failure in a row
    int GrowRetryIn = 0;
    int GrowRetryWait = 0;
    // the same for AllocComputeWork, apart from the grows': after it failed, how many more renders
    // Compute's passes draw without trying it (AllocRetryIn), and how many it waited last time
    int AllocRetryIn = 0;
    int AllocRetryWait = 0;
    bool HiresCoordinates {};
    // the next frame is drawn even if it's the same: ResizeTargets made a new, empty Framebuffer,
    // the hi-res coordinates setting changed how the polygons are set up, a reset emptied the
    // texture cache, or the last frame wasn't drawn for want of room (GrowWorkBuffers)
    bool ForceRender = true;
    // the texture cache was emptied (Reset) and nothing was drawn since, so what the image was
    // drawn with isn't cached any more. for ComputeOpt_TexSkip
    bool TexcacheEmptied = false;

    // the COMPWHY log (GPU::ComputeWhy), zeroed with every line: why RenderFrame drew. a render
    // can have several causes, and Sole counts the ones that had only that one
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

    // Mali diagnostics (docs/compute-on-mali.md): GPU::ComputeBin and ComputeSSBO as the
    // programs are compiled for (a change recompiles them at RenderFrame, like ComputeOpt), and
    // GPU::ComputeCheck's readback (RunCheck): its own program and scratch buffer, made at the
    // first check, and the renders with polygons counted to pick every Nth
    int BinMode = 0;
    bool SetupSSBO = false;
    int CalcMode = 0;
    // GPU::ComputeFlat as compiled: starts at GPU's default, so only the switch compiles twice
    int FlatMode = 1;
    // GPU::PreciseDepth: PreciseZ is what the programs are compiled for (taken from PreciseZWanted
    // when a batch starts), PreciseZWanted the setting, from Reset (so the first compile has it)
    // and every RenderFrame, where a change recompiles like ComputeOpt
    bool PreciseZ = false;
    bool PreciseZWanted = false;
    GLint MaxTexBufferSize = 0;
    GLuint ShaderCheckSetup = 0;
    bool CheckSetupFailed = false;
    GLuint CheckScratch = 0;
    GLsizeiptr CheckScratchSize = 0;
    u32 CheckRenders = 0;
    void RunCheck(int numPolygons, u32 numVariants, int numSetupIndices, u32 totalTileBound);

    // GPU::ComputePace: a fence for each render the GPU hasn't finished, oldest first. past the
    // room for them the oldest is forgotten
    static constexpr int MaxPaceFences = 8;
    GLsync PaceFences[MaxPaceFences] {};
    int PaceFenceCount = 0;
    // the last render was left out for pacing (mode 2) or by adaptive 3D, so the image is older
    // than the scene and the next render isn't skipped as identical. PaceRedraw is set while
    // RedrawSkippedFrame draws it after all, and PaceRenderNs is when the last render was submitted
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
    void DropPaceFences() noexcept;
    void PopPaceFences(int count) noexcept;
    void UpdatePace(const GPU& gpu) noexcept;
    void WaitForPace() noexcept;
    bool CanSkipForPace(const GPU& gpu, bool keep, bool captured) const noexcept;
    u32 AdaptiveSkipWhy(const GPU& gpu, bool keep, bool captured) const noexcept;

    int RequestedViewWidth = 256;
    int ViewWidth = 256;
    int TargetWidth = 256;
    int MaxTargetWidth {};
    // as in GLRenderer: the compositor's (384+2) x scale rows have to fit (see FitScale), plus
    // twice the margin
    int MaxTargetHeight {};
    s64 MaxBufferSize {};
    // the margin, as in GLRenderer, and the 3D image's real height in pixels, (192 + 2 x TargetMargin)
    // x scale (ScreenHeight is that rounded up to whole coarse tiles)
    int RequestedViewMargin = 0;
    int ViewMargin = 0;
    int TargetMargin = 0;
    int OutputHeight = 0;

    // set per frame, as in GLRenderer: the polygons were built for a wide view, or are drawn into
    // one, and how far to move them when the two widths differ. the same for the margin
    bool WideFrame {};
    s32 WideXAdjust {};
    bool WideFrameY {};
    s32 WideYAdjust {};

    GLCompositor CurGLCompositor;

    int ShaderStepIdx = 0;
    // GPU::ShaderCache, from Reset
    bool UseShaderCache = true;
    // what the program cache did for the batch of compiles in progress, for its save at the end
    // and the COMPSHADER line
    OpenGL::ShaderCacheStats ShaderBatch {};
    s64 ShaderBatchNs = 0;

    void CompileShaderStep(int step);
    void DeleteShaders();

    bool TargetFits(int width, int scale) const noexcept;
    bool BuffersFit(int width, int margin, int scale) const noexcept;
    bool MarginFits(int width, int margin, int scale) const noexcept;
    int ResolveViewMargin(int margin, int width, int scale) noexcept;
    int FrameTargetMargin(const GPU& gpu, int targetWidth) const noexcept;
    bool ScaleFits(int scale) const noexcept;
    int FitScale(int scale) const noexcept;
    int ResolveViewWidth(int width, int scale) noexcept;
    void ResizeTargets(int scale, bool highResolutionCoordinates, int targetWidth, int targetMargin);
    bool AllocTileMemory(int workTiles);
    bool AllocXSpans(int spans);
    void GrowWorkBuffers(u32 workTiles, u32 spans);
    int FrameTargetWidth(const GPU& gpu) noexcept;
    void KeepFramebuffer() noexcept;
    void ReadBackCaptureFrame(GLuint pixelBuffer, GLsync& fence) noexcept;
    [[nodiscard]] int ResolveCaptureSpinUs(int requested) const noexcept;
    void DropEarlyCapture() noexcept;
    s32 WideVertexX(s32 hiresx) const;
    s32 WideVertexY(s32 hiresy) const;

    void SetupAttrs(SpanSetupY* span, Polygon* poly, int from, int to);
    void SetupYSpan(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int from, int to, int side, s32 positions[10][2]);
    void SetupYSpanDummy(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int vertex, int side, s32 positions[10][2]);

    bool CompileShader(GLuint& shader, const std::string& source, const std::initializer_list<const char*>& defines);
    std::string ShaderPrelude(const std::string& source, const char* const* defines, size_t numDefines, bool fetch,
        bool interpolatesZ, std::string& fileName, std::string& name) const;
    // the passes from the clears to DepthBlend, and the final pass of either renderer (SporkGL reads
    // its targets instead of ResultValue). DrawCompute returns whether the render is W-buffered
    bool DrawCompute(GPU& gpu, int numPolygons, u32 numVariants, int numSetupIndices, int numYSpans,
        const Variant* variants, const u32* variantTileBound, u32 totalTileBound);
    void RunFinalPass(const GPU& gpu, bool spork);

    /*
        SporkGL (GPU::SporkGL, docs/plan-sporkgl.md, GPU3D_Compute_Spork.cpp): a mode of this
        renderer. the polygon setup and InterpSpans are Compute's; then the GPU's rasteriser draws
        each polygon's grown hull in polygon order into four integer targets, and a fragment shader
        runs Rasterise's per-pixel body and DepthBlend's visit on the state framebuffer fetch gives,
        so the six words DepthBlend would store are in the targets, which the final pass reads.
        a render it can't draw the same is drawn with Compute's passes (SporkFallback). a session
        it can't run in at all (no fetch, a program that doesn't build, no targets) is drawn with
        Compute's after one Warn line, until GPU::SporkGL goes to 0
    */
    // GPU::SporkGL as Reset and RenderFrame last saw it, 0 to 4
    int SporkWanted = 0;
    // the batch in progress has SporkGL's programs after Compute's 33, decided at its first step
    bool SporkBatch = false;
    // its programs and targets are made for the targets as they are
    bool SporkReady = false;
    // the session fallback happened (and was logged), cleared when GPU::SporkGL goes to 0
    bool SporkFailed = false;
    // GL_EXT_shader_framebuffer_fetch, and how many storage blocks a fragment shader can read
    // (SporkGL reads the X spans), from New
    bool HasFramebufferFetch = false;
    GLint MaxFragmentSSBOs = 0;
    // GL_RENDERER names an Adreno GPU, from New: GPU::SporkBatchDraws -1 batches the draws there
    bool IsAdreno = false;
    // GL_RENDERER names a Tegra GPU, from New: GPU::CaptureSpinUs -1 resolves to 0 there
    bool IsTegra = false;
    // GPU::SporkBatchDraws as Reset last saw it
    int SporkBatchDrawsWanted = -1;
    // whether the programs were built for batched draws, and why, for the SPORK line: "1:gpu" or
    // "0:gpu" (by IsAdreno), "1:switch" or "0:switch", "0:fallback" (the batched programs didn't
    // build), "-" before the first build. set while the programs are built, before SporkReady, so
    // the draws always match the programs
    bool SporkBatched = false;
    const char* SporkBatchWhy = "-";
    // GPU::SporkRowBin as Reset last saw it, and whether the programs were built for it and why,
    // for the SPORK line: "1:default" (the switch unset), "1:switch" or "0:switch", "0:limit"
    // (the ranges could pass GL_MAX_TEXTURE_BUFFER_SIZE), "0:fallback" (its pass didn't build),
    // "-" before the first build. set at the programs' first step, like SporkBatched
    int SporkRowBinWanted = -1;
    bool SporkRowBinned = false;
    const char* SporkRowBinWhy = "-";
    // its pass, and the ranges it writes, one word per X span: a texture buffer the pass writes on
    // image unit 2 and the draws read on texture unit 2, sized with the X spans (AllocXSpans). all
    // three exist only while SporkRowBinned, but SporkRowBinned can stay true without them (after
    // SporkGL goes off, after FailSpork, and from the programs' first step to MakeSporkTargets), so
    // every use goes by SporkReady as well
    GLuint ShaderSporkRowBin {};
    GLuint SporkRowBinTex {}, SporkRowBinBuffer {};
    // units 0 to 2 keep what the other draws and passes bind there, so a batched draw's textures
    // start at 3. 13 units (3 to 15) don't link on the Adreno 722 ("Sampler location or component
    // exceeds max allowed"); 8 do
    static constexpr int SporkFirstBatchUnit = 3, SporkMaxBatchUnits = 8;
    // a program for each Rasterise program, by kind and Z or W buffer, with its ColorDither
    // location, looked up: Adreno's fetch takes uniform locations of its own, which explicit ones
    // can collide with
    enum
    {
        SporkKind_NoTexture, SporkKind_NoTextureToon, SporkKind_NoTextureHighlight, SporkKind_UseTextureDecal,
        SporkKind_UseTextureModulate, SporkKind_UseTextureToon, SporkKind_UseTextureHighlight, SporkKind_ShadowMask,
        SporkKind_Count
    };
    // its batch steps: a program of each kind for Z and W, then the final pass variants that read
    // the targets. the last also makes the targets
    static constexpr int SporkSteps = SporkKind_Count * 2 + 8;
    GLuint ShaderSpork[SporkKind_Count][2] {};
    GLint SporkColorDitherLoc[SporkKind_Count][2] {};
    // the ColorDither each program has (a program keeps its uniforms), -1 after it was built
    int SporkColorDitherSet[SporkKind_Count][2] {};
    GLuint ShaderSporkFinal[8] {};
    // the targets, ScreenWidth x ScreenHeight: color, depth and attr as RG32UI (.x the first layer,
    // .y the second), stencil (bits 0-1) and prevIsShadowMask (bit 2) as R32UI
    GLuint SporkTex[4] {};
    GLuint SporkFramebuffer {};
    GLuint SporkVertexArray {}, SporkVertexBuffer {}, SporkIndexBuffer {};
    // the vertex shader's reads: RenderPolygonMemory as an R32UI texture buffer, and the render's
    // InvTextureSize for each variant (SporkVariantBlock)
    GLuint SporkPolygonTex {}, SporkVariantBuffer {};
    // each polygon's corners, x and y in pixels and the polygon's index, filled after the setup loop
    // for a render SporkGL draws (SetSporkGeometry): its grown hull's (at most 14: 10 vertices and
    // the box's 4) or its box's 4, in order around it. SporkIndices has each polygon's triangles,
    // (0, k, k + 1) for each k as corner numbers, drawn as indexed GL_TRIANGLES; SporkFirstIndex
    // where each polygon's start, and after the last polygon the count
    static constexpr int SporkMaxVertices = 14;
    // a polygon's most indices: 3 for each of its at most 12 triangles
    static constexpr int SporkMaxIndices = 3 * (SporkMaxVertices - 2);
    static_assert(PolygonRAMSize * SporkMaxVertices <= 65536, "a corner's number wouldn't fit in a u16 index");
    s32 SporkVertices[PolygonRAMSize * SporkMaxVertices * 3];
    u16 SporkIndices[PolygonRAMSize * SporkMaxIndices];
    u32 SporkFirstIndex[PolygonRAMSize + 1];
    // where each polygon's corners start in SporkVertices, and after the last polygon the count
    u32 SporkFirstVertex[PolygonRAMSize + 1];
    // batched draws: each draw's first polygon, and after the last draw the polygon count, and each
    // polygon's texture unit in its draw (PlanSporkBatches)
    u16 SporkDrawFirst[PolygonRAMSize + 1];
    u8 SporkUnit[PolygonRAMSize];
    u32 SporkVertexCount = 0, SporkIndexCount = 0;
    // the setup loop's scaled positions of each polygon, which SetSporkGeometry reads after it
    s32 SporkPositions[PolygonRAMSize][10][2];
    // check mode (GPU::SporkGL 2): the compare program, built at the first check after a batch, and
    // its buffer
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
    // debug only: the SPORK line, zeroed with every line: renders by SporkWhy, draw calls, Compute's
    // work buffers allocated for a render and the CPU time that took. then, summed over the renders
    // SporkGL drew: the emulator thread's time in RenderFrame before the hulls (but the pace wait),
    // in SetSporkGeometry, in DrawSpork's uploads, in the rest of DrawSpork, in the pace wait, in
    // GetLine's wait for the capture after it, and in all of RenderFrame; and the vertices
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
    // debug only: the SPORKMEM line is due, once for each ResizeTargets and each time SporkGL's
    // targets are made
    bool SporkMemPending = false;
    // and in check mode the SPORKCHECK line: renders compared, those with a mismatch, mismatches
    // per word (color, depth, attr of the first layer, then the second) and the first mismatching pixel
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
};

}

#endif