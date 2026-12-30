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

#ifdef OGLRENDERER_ENABLED
#include "GPU3D.h"
#include "GPU3D_Adaptive.h"
#include "NonStupidBitfield.h"
#include "GPU_OpenGL.h"
#include "GPU_Pace.h"
#include "OpenGLSupport.h"
#include "GPU3D_GLStats.h"
#include "GPU3D_CaptureReadback.h"
#include "GPU3D_Hash3D.h"
#include "GLThread.h"
#include "GPU3D_OpenGLTexHeap.h"
#include "WideMelon.h"

namespace melonDS
{
class GPU;

class GLRenderer : public Renderer3D
{
public:
    ~GLRenderer() override;
    void Reset(GPU& gpu) override;

    void SetRenderSettings(bool betterpolygons, int scale) noexcept;
    void SetBetterPolygons(bool betterpolygons) noexcept;
    void SetScaleFactor(int scale) noexcept;
    [[nodiscard]] bool GetBetterPolygons() const noexcept { return BetterPolygons; }
    [[nodiscard]] int GetScaleFactor() const noexcept { return ScaleFactor; }
    // GPU::OutputCap: the most times native size the frontend shows; call before every frame on the GL thread.
    void SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept;
    [[nodiscard]] int GetOutputScale() const noexcept { return CurGLCompositor.GetScaleFactor(); }

    // WideMelon: 3D view width in native pixels (even, 256..768); GetOutputWidth lags GetViewWidth by a frame or more.
    void SetViewWidth(int width) noexcept;
    [[nodiscard]] int GetViewWidth() const noexcept override { return ViewWidth; }
    [[nodiscard]] int GetOutputWidth() const noexcept override { return TargetWidth; }
    // WideMelon camera stage 2: 3D rows above and below the 192 (0..128), with the width's rules; GetOutputMargin lags.
    void SetViewMargin(int margin) noexcept;
    [[nodiscard]] int GetViewMargin() const noexcept override { return ViewMargin; }
    [[nodiscard]] int GetOutputMargin() const noexcept override { return TargetMargin; }
    // The view shift: native column 0 and line 0 offsets, clamped to the view; the output's lags like its width.
    void SetViewShift(int x, int y) noexcept;
    [[nodiscard]] int GetViewShiftX() const noexcept override { return ViewShiftX; }
    [[nodiscard]] int GetViewShiftY() const noexcept override { return ViewShiftY; }
    [[nodiscard]] int GetOutputShiftX() const noexcept override { return TargetShiftX; }
    [[nodiscard]] int GetOutputShiftY() const noexcept override { return TargetShiftY; }
    // Whether targets of WideMelon's widest and tallest view fit the GPU at this scale, so a wider view keeps its width.
    [[nodiscard]] bool FitsWidestView() const noexcept
    {
        return TargetFits(WideMelon::MaxWidth, ScaleFactor) && MarginFits(WideMelon::MaxMargin, ScaleFactor);
    }
    [[nodiscard]] bool RunsHiresCapture(int debug) const noexcept override { return Worker ? WorkerRunsHiresCapture : CurGLCompositor.RunsHiresCapture(debug); }

    void VCount144(GPU& gpu) override {};
    void RenderFrame(GPU& gpu) override;
    void Stop(const GPU& gpu) override;
    u32* GetLine(int line) override;

    void SetupAccelFrame() override;
    void PrepareCaptureFrame() override;
    void FlushCommands() override;
    void Blit(const GPU& gpu) override;
    // HalfCamera: RenderFrame copies what it draws and hands it to GL before returning, so nothing reads the polygons after.
    [[nodiscard]] bool CanDrawReplayedScene() const noexcept override { return true; }

    [[nodiscard]] bool SupportsBlitAfterRender() const noexcept override { return true; }
    bool KeepFrameForBlit(const GPU& gpu) override;
    void PrepareEarlyCaptureFrame() override;
    bool TakeEarlyCaptureFrame(bool use) override;

    void SetOutputTexture(int buffer, u32 texture) override;
    void BindOutputTexture(int buffer) override;
    void SetOutputDepthTexture(int buffer, u32 texture) override;
    bool SetupAccelDepth(DepthCamera& camera) override;
    void SetSunShadows(const SunShadows& sun) override { Sun = sun; }
    void SetHiddenTextures(const u32* hashes, u32 count) override;
    void SetLightTextures(const u32* hashes, u32 count) override;
    void SetUiTextures(const u32* hashes, u32 count) override;
    void SetFocusTextures(const u32* hashes, u32 count) override;
    void SetTextureListing(bool on) override;
    const TextureList* GetTextureList() const override { return TexList.get(); }
    bool TakeOutputLayout(int buffer, OutputLayout& layout) override { return CurGLCompositor.TakeOutputLayout(buffer, layout); }
    void SavestateLoaded() override;
    [[nodiscard]] bool NeedsCaptureRedraw() const noexcept override { return AdaptiveStale; }
    void RedrawSkippedFrame(GPU& gpu) override;
    void SetGLThread(const GPU& gpu, GLThread* thread) override;
    void GLFrameDone(const GPU& gpu) override;

    // Debug only: the compositor's passes for GLTimers and Hash3DLogging; no-ops in release builds.
    void BeginGPUTimer(int pass) override;
    void EndGPUTimer() override;
    void QueueHash3D(GPU& gpu, u32 frame) override;

    static std::unique_ptr<GLRenderer> New() noexcept;
private:
    // Used by New()
    GLRenderer(GLCompositor&& compositor) noexcept;

    // GL version requirements
    // * texelFetch: 3.0 (GLSL 1.30)     (3.2/1.50 for MS)
    // * UBO: 3.1

    struct RendererPolygon
    {
        Polygon* PolyData;

        u32 NumIndices;
        u32 IndicesOffset;
        // GPU::GLSeams bit 1: the polygon's skirt (BuildSkirt), drawn after the opaque pass
        u32 NumSkirtIndices;
        u32 SkirtIndicesOffset;
        GLuint PrimType;

        u32 RenderKey;
        // The vertices' second polygon word: TexParam's VRAM offset, or 0x40000000 | heap offset with GLTexCache, plus bits 22-23.
        u32 TexWord;
        // the polygon's texture is one of the light textures (VtxAttr_Light)
        bool Light;
        // or one of the UI textures (VtxAttr_Ui)
        bool Ui;
    };

    // The thread that has the context, or null when the caller has it; docs/code-notes.md of the app says who owns what then.
    GLThread* Worker = nullptr;
    u64 WorkerRenderTicket = 0;
    // emulator thread: what SetOutputNeed was last asked with
    std::array<int, 12> WorkerOutputNeed {};
    // emulator thread: the compositor's answers as of the last GLFrameDone
    bool WorkerRunsHiresCapture = false;
    int WorkerFailedBits = 0;
    // the job that maps and converts the capture readback, 0 when GetLine(0) has taken its image
    u64 WorkerMapTicket = 0;
    // GetLine hands out the job's conversion of a line once, then converts it again as it does without the thread.
    std::array<bool, 192> WorkerLineReady {};
    template <typename F>
    void OnGL(GLThread::Kind kind, F&& job)
    {
        if (Worker)
            Worker->Post(kind, std::forward<F>(job));
        else
            job();
    }
    // OnGL for what isn't part of every frame, as it waits for the job
    template <typename F>
    void OnGLNow(GLThread::Reason reason, F&& job)
    {
        if (Worker)
            Worker->Run(reason, std::forward<F>(job));
        else
            job();
    }
    void ResetState(GPU& gpu);
    void ApplyOutputNeed(const GPU& gpu, int frontendNeed) noexcept;
    void QueueCaptureMap() noexcept;
    void ConvertLine(u32* image, int line) noexcept;
    void BlitFrame(const GPU& gpu, const GLBlitInputs& in) noexcept;
    void HashFrame3D(u32 frame);
    void DrawFrame(GPU& gpu, bool at215, bool keep, bool captured);

    // The changed chunks of the flat VRAM copies for the render to upload; its job owns them until it's done.
    struct TextureChanges
    {
        NonStupidBitField<512*1024 / 512> Texture;
        NonStupidBitField<128*1024 / 512> TexPal;
        bool TextureChanged = false, TexPalChanged = false;
    } FrameChanges;

    GLCompositor CurGLCompositor;
    // PolygonRAMSize: WideMelon's wide list can hold that many
    RendererPolygon PolygonList[PolygonRAMSize] {};

    // Shader variants: fragCount, fetch (RenderShader[2 + wbuffer]), nodiscard [4], full twin, edge, and edge 2.
    bool BuildRenderShader(bool wbuffer, bool fragCount = false, bool fetch = false, bool nodiscard = false, bool full = false, int edge = 0);
    void UseRenderShader(bool wbuffer, int mode, bool fetch = false, bool nodiscard = false, bool full = false);
    bool PrepareFullShaders();
    void DropFullShaders();
    bool PrepareEdgeShaders();
    void DropEdgeShaders();
    void BuildEdges(const RendererPolygon* rp, u32 vidxFirst, u32 vidxEnd);
    static bool PolyFull(const RendererPolygon* rp) { return (rp->RenderKey & RenderKey_TexFull) != 0; }
    bool PrepareFetchShaders();
    bool PrepareNoDiscardShader();
    void SetRenderVariant(int probe, bool cache, bool only, bool wrapvs, bool color, bool colorOnly);
    void UpdateRenderVariant(const GPU& gpu);
    void SetupPolygon(RendererPolygon* rp, Polygon* polygon) const;
    u32* SetupVertex(const Polygon* poly, int vid, const Vertex* vtx, u32 vtxattr, u32 texword, u32* vptr) const;
    u32 HiresToPos(s32 scaled) const;
    u32 WideVertexX(s32 hiresx) const;
    u32 WideVertexY(s32 hiresy) const;
    int TargetRow(int line) const noexcept;
    bool TargetFits(int width, int scale) const noexcept;
    bool MarginFits(int margin, int scale) const noexcept;
    int ResolveViewMargin(int margin, int width, int scale) noexcept;
    void ResolveViewShift() noexcept;
    bool ScaleFits(int scale) const noexcept;
    int FitScale(int scale) const noexcept;
    int ResolveViewWidth(int width, int scale) noexcept;
    // the targets' width, margin and shift (TargetWidth and the rest)
    struct TargetView
    {
        int Width = 256;
        int Margin = 0;
        int ShiftX = 0;
        int ShiftY = 0;
        bool operator==(const TargetView& other) const noexcept
        {
            return Width == other.Width && Margin == other.Margin && ShiftX == other.ShiftX && ShiftY == other.ShiftY;
        }
        bool operator!=(const TargetView& other) const noexcept { return !(*this == other); }
    };
    [[nodiscard]] TargetView CurrentTarget() const noexcept { return {TargetWidth, TargetMargin, TargetShiftX, TargetShiftY}; }
    TargetView FrameTarget(const GPU& gpu) noexcept;
    bool ResizeTargets(bool betterpolygons, int scale, const TargetView& target) noexcept;
    void FillNewColorBuffer(GLuint lastColorTex, int lastW, int lastH) noexcept;
    void KeepColorBuffer() noexcept;
    void ResolveDepth(const GPU3D& gpu3d) noexcept;
    void FreeDepthOut() noexcept;
    void ReadBackCaptureFrame(CaptureReadback::Buffer& buffer) noexcept;
    void BlitNativeToDownscale() noexcept;
    void BuildPolygons(RendererPolygon* polygons, int npolys);
    struct SunFrame;
    struct SunClipVertex;
    bool PrepareSunFrame(const GPU3D& gpu3d, SunFrame& frame) const;
    static int ClipSunShadow(const SunFrame& frame, const SunClipVertex* in, int n, SunClipVertex* out);
    static int SunShadowPolygon(const SunFrame& frame, const GPU& gpu, const Polygon* poly, const std::array<double, 16>& inverse,
                                SunClipVertex* out);
    u32* SetupSunVertices(const SunFrame& frame, const RendererPolygon* rp, const SunClipVertex* shadow, int n, u32* vptr) const;
    void BuildSunShadows(const GPU& gpu, int npolys);
    void DrawSunShadows();
    static bool GrowsSeams(const Polygon* poly);
    void BuildSkirt(RendererPolygon* rp, u32 rim, u32& vidx, u32& sidx);
    int RenderSkirtBatch(int i) const;
    int RenderSinglePolygon(int i) const;
    int RenderPolygonBatch(int i) const;
    void ClearShadowMaskLines(const Polygon* polygon, const bool* lastWasMask) const;
    void SetDepthBias(float bias);
    void SetPolygonDepthBias(u32 polyattr);
    void ClassifyTransAlpha(const GPU& gpu);
    u8 TextureAlphaClass(const u8* vram, u32 texparam);
    void LogFrameStats(const GPU3D& gpu3d);
    int BeginShadowLogQuery();
    void LogShadowPolygon(char type, int i, int query);
    void FlushShadowLog();
    static GLboolean TransTagMask(GLboolean tagmask, u32 polyattr);
    void NeedsDraws(int i, bool needopaque, bool redrawn, bool& drawopaque, bool& drawtrans) const;
    void RenderOpaquePass(bool wbuffer, GLboolean fogenable, GLboolean tagmask);
    void RenderClear0Pass(const GPU3D& gpu3d, bool wbuffer, GLboolean fogenable, GLboolean tagmask);
    void RenderTranslucentPass(bool wbuffer, GLboolean fogenable, GLboolean tagmask, bool pass2);
    void RenderEdgeFogPass(const GPU3D& gpu3d, bool wbuffer);
    void RenderSceneChunk(const GPU3D& gpu3d, int y, int h);
    void SyncTextureCaches(const GPU& gpu, NonStupidBitField<512*1024 / 512>& textureDirty, NonStupidBitField<128*1024 / 512>& texPalDirty,
                           bool& textureChanged, bool& texPalChanged);
    bool DecideDraw(GPU& gpu, bool at215, bool keep, bool captured, const NonStupidBitField<512*1024 / 512>& textureDirty,
                    const NonStupidBitField<128*1024 / 512>& texPalDirty, bool textureChanged, bool texPalChanged);
    void FillShaderConfig(GPU& gpu);
    void UploadTextureMemory(const GPU& gpu, const NonStupidBitField<512*1024 / 512>& textureDirty,
                             const NonStupidBitField<128*1024 / 512>& texPalDirty, bool textureChanged, bool texPalChanged);
    void DrawClearPlane(const GPU& gpu);
    int CollectPolygons(const GPU& gpu, bool texturing, bool& anyOpaqueDraw);
    void UploadGeometry();

    enum
    {
        RenderMode_Opaque = 0,
        RenderMode_Translucent,
        RenderMode_ShadowMask,
    };


    GLuint ClearShaderPlain {};
    // clear bitmap (DISP3DCNT bit 14), sampling slots 2 and 3 of texture VRAM from TexMem
    GLuint ClearShaderBitmap {};

    static constexpr int FullShader = 5;
    static constexpr int EdgeShader = 10;
    // [20] to [29]: the same with GPU::GLEdgeFast bit 1's flat varyings (EdgeLines), for those frames
    static constexpr int EdgeLineShader = 20;
    static constexpr int NumRenderShaders = 30;
    GLuint RenderShader[NumRenderShaders] {};
    GLint RenderModeULoc[NumRenderShaders] {};
    GLint DepthBiasLoc[NumRenderShaders] {};
    float DepthBias[NumRenderShaders] {};
    int CurShaderID = -1;
    int CurRenderMode = -1;

    // GL_EXT_shader_framebuffer_fetch is listed; FetchShadersTried means a build was tried since the last drop.
    bool HasFramebufferFetch = false;
    bool FetchShadersTried = false;
    // Per frame: GLTransSkip bit 2 with clear alpha 0 and the programs; the clear0 pass is left out.
    bool FetchClear0 = false;
    // GLNoDiscard: NoDiscardTried, and the per-frame NoDiscard flag that marks polygons with RenderKey_NoDiscard.
    bool NoDiscardTried = false;
    bool NoDiscard = false;
    // RenderKey bit 15 marks opaque polygons for the no-discard program; it splits batches only.
    static constexpr u32 RenderKey_NoDiscard = 0x8000;
    // TexProbe and TexCache are what the render programs were built with; the Asked values are the last switches.
    int TexProbe = 0;
    int TexProbeAsked = 0;
    bool TexCache = false;
    int TexCacheAsked = 0;
    // GLTexCache: RenderShader[0] to [4] lack the old decode path; CacheFailed turns the cache off; FailTwins is a debug test.
    bool TexCacheOnly = false;
    // GLTexCache bit 6: the heap lookup programs make per-polygon wrap constants in the vertex shader.
    bool TexWrapVS = false;
    // GLTexCache bit 7 (measurement only) reads the color plane; TexColorOnly (bit 8) is debug.
    bool TexColorPlane = false;
    bool TexColorOnly = false;
    static constexpr u32 TexWord_Color = 0x400000;
    static constexpr u32 TexWord_RecAlpha = 0x800000;
    bool CacheFailed = false;
    bool FailTwins = false;
    static constexpr u32 RenderKey_TexFull = 0x40000;

    GLuint FinalPassEdgeShader {};
    GLuint FinalPassFogShader {};
    // kFinalPassEdgeFS's uEdgeScale, uDepthUnbias, uClearPolyID, uClearDepth, uEdgeFast
    GLint EdgeULoc[5] {};

    // GLEdgeMark, per frame: 1 or 2 means opaque draws use the edge builds writing attr G; 0 means none.
    int EdgeMark = 0;
    bool EdgeShadersFailed = false;
    // GLEdgeFast, per frame: bit 0 scissors the edge pass to OpaqueBox, bit 1 carries edges as flat varyings.
    int EdgeFast = 0;
    int EdgeSet = EdgeShader;
    // The EdgeLines builds failed once: bit 1 draws from the texture; FailEdgeLines is a debug test.
    bool EdgeLinesFailed = false;
    bool FailEdgeLines = false;
    s32 OpaqueBox[4] {};
    // GLEdgeMark 1: each polygon's outline, one RGBA32F texel per edge, 1024 wide, unit 5, plus EdgeInfoBuffer.
    static constexpr u32 EdgeTexWidth = 1024;
    static constexpr u32 MaxEdges = PolygonRAMSize * 10;
    // the first edge is 16 bits of the vertex's edge info
    static_assert(MaxEdges <= 65536);
    GLuint EdgeTexID {};
    GLuint EdgeInfoBufferID {};
    u32 NumEdges = 0;
    float EdgeData[MaxEdges * 4] {};

    // std140 compliant structure
    struct
    {
        float uScreenSize[2];       // vec2       0 / 2
        u32 uDispCnt;               // int        2 / 1
        u32 __pad0;
        float uToonColors[32][4];   // vec4[32]   4 / 128
        float uEdgeColors[8][4];    // vec4[8]    132 / 32
        float uFogColor[4];         // vec4       164 / 4
        float uFogDensity[34][4];   // float[34]  168 / 136
        u32 uFogOffset;             // int        304 / 1
        u32 uFogShift;              // int        305 / 1
        float uPosScale = 1.0f;     // float      306 / 1
        u32 _pad1;                  // int        307 / 1
    } ShaderConfig {};

    GLuint ShaderConfigUBO {};
    int NumFinalPolys {}, NumOpaqueFinalPolys {};

    GLuint ClearVertexBufferID = 0, ClearVertexArrayID {};
    GLint ClearUniformLoc[4] {};
    GLint ClearBitmapULoc[3] {}; // uScale, uOffset, uOpaquePolyID

    // vertex buffer
    // * XYZW: 4x16bit
    // * RGBA: 4x8bit
    // * ST: 2x16bit
    // * polygon data: 3x32bit (polygon attrib, texture VRAM offset, (texture attrib (low 16 bit), texture palette (high 16 bit))
    //
    // polygon attributes:
    // * bit4-7, 11, 14-15, 24-29: POLYGON_ATTR
    // * bit16-20: Z shift
    // * bit8: front-facing (?)
    // * bit9: W-buffering (?)

    GLuint VertexBufferID {};
    // A bank's vertices plus three per polygon for the wide list, and four skirt corners per polygon; indices stay under 65536.
    static constexpr u32 MaxGLVertices = VertexRAMSize + 3 * PolygonRAMSize + 4 * PolygonRAMSize;
    u32 VertexBuffer[MaxGLVertices * 7] {};
    u32 NumVertices {};

    GLuint VertexArrayID {};
    GLuint IndexBufferID {};
    // the most a polygon takes is BetterPolygons' 10 triangles, then the skirts' (GPU::GLSeams bit 1)
    static constexpr u32 MaxSkirtIndices = PolygonRAMSize * 24;
    u16 IndexBuffer[PolygonRAMSize * 30 + MaxSkirtIndices] {};
    u32 NumIndices {};
    // GPU::GLSeams bit 1: the skirts' triangles while BuildPolygons builds, then copied after the polygons'
    u16 SkirtIndexBuffer[MaxSkirtIndices] {};
    // GPU::GLEdgeMark 1: a word per vertex of VertexBuffer, see EdgeTexID
    u32 EdgeInfoBuffer[MaxGLVertices] {};
    // GPU::GLEdgeFast bit 1: 12 floats a vertex (locations 5 to 7), up to 4 edges of its polygon
    float EdgeLineBuffer[MaxGLVertices * 12] {};
    GLuint EdgeLineBufferID {};

    GLuint TexMemID {};
    GLuint TexPalMemID {};

    // GLTexCache: TexHeapID (decoded texel records, unit 2), TexPalLinearID (palette, unit 3) and TexHeap.
    GLuint TexHeapID {};
    GLuint TexPalLinearID {};
    // GLTexCache 128: the color plane, RGB5_A1 1024 x TexHeapRows, unit 4, made with the heap.
    GLuint TexColorID {};
    u32 TexHeapRows = 0;
    std::unique_ptr<GLTexHeap> TexHeap;
    bool CreateTexCache(int mode);
    void DeleteTexCache();
    bool AssignTexCache(const GPU& gpu, bool texturing);
    void TexCacheOff();
    // the frame's changed texture chunks, for InvalidateOpaqueTex and the heap
    TexDirtyPrefix TextureDirtyPrefix;
    // and the changed palette chunks, for the heap's color planes (GPU::GLTexCache 128, step 4b)
    TexPalDirtyPrefix TexPalettePrefix;

    // Texture VRAM upload tracking uses the shared dirty sets; TexMemDirtyAll forces a full upload after construction or Reset.
    bool TexMemDirtyAll = true;
    // the colour target was reallocated (scale, width): the frame can't be skipped
    bool TargetsChanged = true;
    u16 TexPalConvBuffer[1024 * 48] {};

    int ScaleFactor {};
    // GPU::OutputCap: the need SetOutputNeed last worked out, which ResizeTargets caps the output by
    int OutputNeed = 0;
    // and whether it may cap at a ratio that isn't whole (GPU::OutputCap bit 2, GLCompositor::OutputAnyRatio)
    bool OutputAnyRatio = false;
    bool BetterPolygons {};
    int ScreenW {}, ScreenH {};

    int RequestedViewWidth = 256;
    int ViewWidth = 256;
    int TargetWidth = 256;
    int MaxTargetWidth {};
    // The tallest texture and viewport possible, which the compositor's (384+2) x scale rows plus margin must fit.
    int MaxTargetHeight {};
    // The margin asked for, the one new geometry gets, and the targets'.
    int RequestedViewMargin = 0;
    int ViewMargin = 0;
    int TargetMargin = 0;
    // the shift asked for (SetViewShift), the one new geometry gets (clamped to ViewWidth and ViewMargin) and the targets'
    int RequestedViewShiftX = 0, RequestedViewShiftY = 0;
    int ViewShiftX = 0, ViewShiftY = 0;
    int TargetShiftX = 0, TargetShiftY = 0;
    // the targets' columns left of native column 0 and rows above DS line 0
    [[nodiscard]] int TargetLeft() const noexcept { return (TargetWidth - WideMelon::NativeWidth) / 2 + TargetShiftX; }
    [[nodiscard]] int TargetTop() const noexcept { return TargetMargin + TargetShiftY; }

    // Per frame: polygons built for a wide view; WideXAdjust and WideYAdjust keep native columns lined up when views differ.
    bool WideFrame {};
    s32 WideXAdjust {};
    bool WideFrameY {};
    // GLSeams, per frame: positions in 1/(1 << PosFrac) target pixels, PosSub keeps the fraction, PosGrow gives skirts.
    int PosFrac = 0;
    bool PosSub = false;
    bool PosGrow = false;
    // GPU::GLSeams as the last frame drawn had it, so a change draws an identical frame again
    int SeamsDrawn = 0;
    s32 WideYAdjust {};
    // The margin the frame's polygons were built for, and their rows above DS line 0.
    int FrameMargin = 0;
    int FrameTop = 0;

    // set per frame from GPU::ShadowMaskLineClear, GPU::ShadowMaskDepthTest and GPU::EqualDepthMargin
    bool ShadowMaskLineClear = true;
    bool ShadowMaskDepthTest = true;
    bool EqualDepthMargin = true;
    // set per frame from GPU::GLTransSkip
    int GLTransSkip = 0;
    // set per frame from GPU::GLEdgeSkip and GPU::GLClearFast
    bool EdgeSkip = false;
    int ClearFast = 0;

    // GLTransSkip bit 1: what a need-opaque polygon's fragments can output (AlphaClass_*), per PolygonList entry.
    enum
    {
        AlphaClass_Full = 1,    // some fragment can have alpha 31: the opaque draw can pass it
        AlphaClass_Partial = 2, // some can have alpha 1-30: the translucent draw can pass it
    };
    u8 TransAlphaClass[PolygonRAMSize] {};
    // The frame's scanned textures, so polygons sharing one scan it once; a slot is in use when stamped this frame.
    static constexpr int TexAlphaSlots = 4096;
    u32 TexAlphaKey[TexAlphaSlots] {};
    u32 TexAlphaStamp[TexAlphaSlots] {};
    u8 TexAlphaValue[TexAlphaSlots] {};
    u32 TexAlphaFrame = 0;

    // GLNoDiscard bit 1: what ScanOpaqueTexture found; TexScan_Opaque means no texel under alpha 31.
    enum
    {
        TexScan_Opaque,
        TexScan_Index0,
        TexScan_Direct0,
        TexScan_Comp0,
        TexScan_OutOfRange,
    };
    // One scanned texture: key, class, and the 512-byte VRAMDirty chunks it read.
    struct OpaqueTexEntry
    {
        u32 Key;
        u16 First0, Last0, First1, Last1;
        u8 Value;
    };
    // Scans kept across frames, found by key; an entry stays until its chunk changes, the cache fills, or Reset.
    static constexpr int OpaqueTexMax = 1024;
    static constexpr int OpaqueTexSlots = 4096;
    OpaqueTexEntry OpaqueTex[OpaqueTexMax] {};
    s16 OpaqueTexIndex[OpaqueTexSlots];
    int NumOpaqueTex = 0;
    u8 ScanOpaqueTexture(const u8* vram, u32 texparam, OpaqueTexEntry& entry);
    u8 OpaqueTexClass(const u8* vram, u32 texparam);
    void ClearOpaqueTex();
    void InvalidateOpaqueTex(const TexDirtyPrefix& dirty);
    void MarkScannedNoDiscard(const GPU& gpu, bool texturing);

    // Debug only (ShadowLogFrames): masks and shadows logged a frame later so occlusion queries finish.
    struct ShadowLogEntry
    {
        char Type;
        int Index;
        u32 Attr;
        bool WBuffer, FacingView;
        s32 YTop, YBottom;
        u32 ZMin, ZMax;
        int Query;
    };
    bool ShadowLogActive = false;
    u32 ShadowLogFrame = 0;
    int NumShadowLogEntries = 0;
    int NumShadowLogQueries = 0;
    ShadowLogEntry ShadowLogEntries[64] {};
    GLuint ShadowLogQueries[64] {};

    GLuint ColorBufferTex {}, DepthBufferTex {}, AttrBufferTex {};
    // BlitAfterReadback: the replaced 3D frame is kept for the Blit, and ColorBufferTex swaps with a spare.
    GLuint KeptColorTex {}, SpareColorTex {};
    // set by KeepFrameForBlit for the next RenderFrame, which clears it
    bool KeepRequested = false;
    // Depth of field: each render's depth resolves into an RGBA8 texture at frame end, as DepthBufferTex is shared and dropped.
    bool DepthWanted = false;
    GLuint DepthOutTex {}, KeptDepthOutTex {}, SpareDepthOutTex {};
    bool DepthOutValid = false, KeptDepthOutValid = false;
    // The camera and scene focus each of those frames was drawn with, swapped with them.
    DepthCamera DepthOutCamera {}, KeptDepthOutCamera {};
    // While depth is wanted, polygons under another camera get VtxAttr_OtherCamera and flag 8 in the depth.
    u8 TagCamera = GPU3D::NoSceneCamera;
    static constexpr u32 VtxAttr_OtherCamera = 1u << 30;
    // The frontend's sun shadows and the last drawn state, so a change redraws an otherwise identical frame.
    SunShadows Sun {};
    SunShadows SunDrawn {};
    // The frontend's hidden textures; CollectPolygons leaves their polygons out of PolygonList entirely.
    std::array<u32, MaxHiddenTextures> HiddenTextures {};
    u32 NumHiddenTextures = 0;
    bool HiddenTexturesChanged = false;
    // Light textures: polygons marked Light get VtxAttr_Light, attr A 0.25 and depth resolve flag 32.
    std::array<u32, MaxLightTextures> LightTextures {};
    u32 NumLightTextures = 0;
    bool LightTexturesChanged = false;
    static constexpr u32 VtxAttr_Light = 1u << 12;
    // UI textures: Ui polygons get attr A 0.125 and depth flag 64, turned into 2D on top by the compositor.
    std::array<u32, MaxUiTextures> UiTextures {};
    u32 NumUiTextures = 0;
    bool UiTexturesChanged = false;
    static constexpr u32 VtxAttr_Ui = 1u << 10;
    // Focus textures: CollectPolygons keeps the scene's biggest such polygon in SceneFocus.
    std::array<u32, MaxFocusTextures> FocusTextures {};
    u32 NumFocusTextures = 0;
    bool FocusTexturesChanged = false;
    DepthFocus SceneFocus {};
    s64 SceneFocusArea = -1;
    // the renders ResolveDepth has resolved, for DepthFocus::Scene
    u32 DepthScenes = 0;
    // Content hashes for hidden, light, UI, focus and listing textures, made on first need and dropped when none do.
    std::unique_ptr<GLTexHashes> TexHashes;
    std::unique_ptr<TextureList> TexList;
    bool HidesTexture(u32 hash) const;
    bool LightsTexture(u32 hash) const;
    bool UiTexture(u32 hash) const;
    bool FocusTexture(u32 hash) const;
    void NoteFocus(const Polygon* polygon);
    void ListTexture(const Polygon* polygon, u32 hash, bool hidden, bool light, bool ui, bool focus);
    // Per frame with depth wanted, a valid camera and Sun on: sun shadows drawn into attr A after the scene.
    struct SunShadow
    {
        u32 IndicesOffset;
        u32 NumIndices;
        bool Full;
        bool Opaque;
        bool Trans;
    };
    SunShadow SunShadowList[PolygonRAMSize] {};
    int NumSunShadows = 0;
    static constexpr u32 VtxAttr_SunShadow = 1u << 13;
    static constexpr float SunShadowDepthBias = 3.0f * 512.0f;
    // DepthResolveFB's attachment, which follows DepthOutTex as it swaps, and whether it was complete
    GLuint DepthResolveFB {}, DepthResolveAttached {};
    bool DepthResolveComplete = false;
    // built the first time depth is wanted; a failed build leaves the frontend without depth
    GLuint DepthResolveShader {};
    GLint DepthResolveWBufferLoc = -1;
    bool DepthResolveFailed = false;
    static DepthCamera ToDepthCamera(const GPU3D::SceneCamera& camera) noexcept;
    // The early readback is still what line 0 would read; anything drawing into the 3D frame clears it.
    bool EarlyCapture = false;
    GLuint DownScaleBufferTex {};
    // only used on the thread that has the context, the swap of its buffers too
    CaptureReadback Readback;

    GLuint MainFramebuffer {}, DownscaleFramebuffer {};
    // GetLine's image, and the one a map job writes until line 0 asks for it
    u32 Framebuffer[2][256*192] {};
    int CurFramebuffer = 0;

    // GLPace: a fence per unfinished Blit, stale after 500 ms and flushed by the first wait, as Blit does not flush it.
    PaceFenceQueue PaceFences {500000000, GL_SYNC_FLUSH_COMMANDS_BIT};
    // the GLPACE log, zeroed with every line
    struct
    {
        s64 StartNs = 0, WaitNs = 0, MaxWaitNs = 0;
        u32 Frames = 0, Waits = 0, Timeouts = 0, Stale = 0;
        int MaxPending = 0;
    } PaceLog;

    void UpdatePace(const GPU& gpu) noexcept;
    void WaitForPace() noexcept;

    // Adaptive3D: the last render was left out, so MainFramebuffer is older than the scene and the next render is not skipped.
    bool AdaptiveStale = false;
    bool AdaptiveRedraw = false;
    s64 AdaptiveRenderNs = 0;
    // line 0 read the 3D back for a display capture since the last RenderFrame at line 215
    bool CapturedSinceRender = false;
    AdaptiveCadence Cadence;
    // Chunks DeriveState handed left-out renders, which the next render uploads; sized like the VRAMDirty sets.
    NonStupidBitField<512*1024 / 512> SkippedTextureDirty;
    NonStupidBitField<128*1024 / 512> SkippedTexPalDirty;
    bool SkippedTextureChanged = false;
    bool SkippedTexPalChanged = false;
    void ResetAdaptive() noexcept;
    u32 AdaptiveSkipGuards(const GPU& gpu, bool keep, bool captured, u32 drawWhy) const noexcept;

#ifdef MELONADE_DEBUG_TOOLS
    // GPU discovery stats are null while their switches are off, so nothing here makes GL calls.
    std::unique_ptr<GLTimerStats> Timers;
    // SCENEFRAGS (SceneStats 2): set up once; RenderShader then holds the counting builds.
    std::unique_ptr<GLFragCounter> FragCounter;
    bool FragCountTried = false;
    GLuint CoverShader = 0;
    // the covered count when the clear alpha is 0 (kCoverAlphaCS), and its uSize
    GLuint CoverAlphaShader = 0;
    GLint CoverAlphaSizeLoc = -1;
    GLint FragPassLoc[NumRenderShaders] {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                         -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                         -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    // HASH3D (GPU::Hash3DLogging)
    std::unique_ptr<Hash3DReadback> Hash3D;
    // GLTRANS (GPU::SceneStats, with GPU::GLTransSkip)
    std::unique_ptr<GLTransStats> TransStats;
    // GLOPAQUE (GPU::SceneStats): the R1 count, after ClassifyTransAlpha
    std::unique_ptr<GLOpaqueStats> OpaqueStats;
    // GLTEXCACHE (GPU::SceneStats, with GPU::GLTexCache on)
    std::unique_ptr<GLTexCacheStats> TexCacheStats;

    void CountOpaqueR1(const GPU& gpu);
    u8 OpaqueTextureClass(const u8* vram, u32 texparam);
    void UpdateDebugStats(const GPU& gpu);
    void UpdateDebugStatsObjects(const GPU& gpu);
    void SetupFragCount();
    void SetFragPass(int pass);
    void CountCoveredPixels();
    void CountCoveredByAlpha();
#endif
};
}
#endif