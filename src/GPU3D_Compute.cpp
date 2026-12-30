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

#include "GPU3D_Compute.h"

#include <assert.h>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>

#include "Utils.h"
#include "Platform.h"
#include "WideMelon.h"

#include "OpenGLSupport.h"
#include "NDS.h"
#include "NDSCart.h"

#include "GPU3D_Compute_Internal.h"

namespace melonDS
{

ComputeRenderer::ComputeRenderer(GLCompositor&& compositor)
    : Renderer3D(true), Texcache(TexcacheOpenGLLoader()), CurGLCompositor(std::move(compositor))
{}

// GPU::ComputeFuse -1 turns fused mode on only on the GPUs where it measured faster than Compute's passes.
static bool FuseAutoFor(const char* renderer, bool tegra)
{
    if (!renderer)
        return false;
    if (tegra || strstr(renderer, "Mali"))
        return true;
    // "Adreno (TM) 840": the first number after the name
    const char* model = strstr(renderer, "Adreno");
    if (!model)
        return false;
    while (*model && (*model < '0' || *model > '9'))
        model++;
    return *model && strtol(model, nullptr, 10) >= 800;
}

void ComputeRenderer::ClearImages() noexcept
{
    // glClearBuffer goes by the scissor test and the color mask, which the compositor sets
    GLint drawFB = 0;
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &drawFB);
    GLboolean scissor = glIsEnabled(GL_SCISSOR_TEST);
    GLboolean colorMask[4] = {};
    glGetBooleanv(GL_COLOR_WRITEMASK, colorMask);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, CaptureFrameBuffer);
    if (Framebuffer != 0)
    {
        // RGBA8
        const GLfloat zero[4] = {0.f, 0.f, 0.f, 0.f};
        glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, Framebuffer, 0);
        glClearBufferfv(GL_COLOR, 0, zero);
    }
    // RGBA8UI, and the attachment the capture readback and HASH3D read through
    const GLuint zeroUI[4] = {0, 0, 0, 0};
    glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    glClearBufferuiv(GL_COLOR, 0, zeroUI);

    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, (GLuint)drawFB);
    if (scissor)
        glEnable(GL_SCISSOR_TEST);
    glColorMask(colorMask[0], colorMask[1], colorMask[2], colorMask[3]);
    // the capture readback and the compositor read them next
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
}

std::unique_ptr<ComputeRenderer> ComputeRenderer::New()
{
    std::optional<GLCompositor> compositor =  GLCompositor::New();
    if (!compositor)
        return nullptr;

    std::unique_ptr<ComputeRenderer> result = std::unique_ptr<ComputeRenderer>(new ComputeRenderer(std::move(*compositor)));

    // the 3D image is a texture, and the compositor draws a viewport as wide
    GLint maxTextureSize = 0;
    GLint maxViewportDims[2] = {};
    glGetIntegerv(GL_MAX_TEXTURE_SIZE, &maxTextureSize);
    glGetIntegerv(GL_MAX_VIEWPORT_DIMS, maxViewportDims);
    result->MaxTargetWidth = std::min(maxTextureSize, maxViewportDims[0]);
    result->MaxTargetHeight = std::min(maxTextureSize, maxViewportDims[1]);
    // and the work buffers grow with the width
    GLint64 maxBufferSize = 0;
    glGetInteger64v(GL_MAX_SHADER_STORAGE_BLOCK_SIZE, &maxBufferSize);
    result->MaxBufferSize = maxBufferSize;
    // for a forced tile size (TileSizeFor)
    GLint maxGroupThreads = 0;
    glGetIntegerv(GL_MAX_COMPUTE_WORK_GROUP_INVOCATIONS, &maxGroupThreads);
    result->MaxGroupThreads = maxGroupThreads;
    // Log the driver once, and the texture buffer limit the setup indices are read under.
    GLint maxTexBuffer = 0;
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &maxTexBuffer);
    result->MaxTexBufferSize = maxTexBuffer;
    // What SporkGL needs: coherent framebuffer fetch and a storage block in a fragment shader.
    glGetIntegerv(GL_MAX_FRAGMENT_SHADER_STORAGE_BLOCKS, &result->MaxFragmentSSBOs);
    // computefuse: FusedTile's sampler array
    GLint computeUnits = 0;
    glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS, &computeUnits);
    result->FuseUnits = std::min(32, (int)computeUnits);
    {
        GLint extensions = 0;
        glGetIntegerv(GL_NUM_EXTENSIONS, &extensions);
        for (GLint i = 0; i < extensions && !result->HasFramebufferFetch; i++)
        {
            const char* name = (const char*)glGetStringi(GL_EXTENSIONS, (GLuint)i);
            result->HasFramebufferFetch = name && strcmp(name, "GL_EXT_shader_framebuffer_fetch") == 0;
        }
    }
    {
        const char* vendor = (const char*)glGetString(GL_VENDOR);
        const char* renderer = (const char*)glGetString(GL_RENDERER);
        const char* version = (const char*)glGetString(GL_VERSION);
        const char* glsl = (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION);
        result->IsAdreno = renderer && strstr(renderer, "Adreno");
        result->IsTegra = renderer && strstr(renderer, "Tegra") != nullptr;
        result->FuseAuto = FuseAutoFor(renderer, result->IsTegra);
        // fuseauto: what GPU::ComputeFuse -1 (unset, the default) does on this GPU
        Platform::Log(Platform::LogLevel::Info, "COMPGL vendor=\"%s\" renderer=\"%s\" version=\"%s\" glsl=\"%s\" maxtexbuffer=%d "
            "fetch=%d maxfragssbo=%d fuseauto=%d\n", vendor ? vendor : "?", renderer ? renderer : "?", version ? version : "?",
            glsl ? glsl : "?", maxTexBuffer, result->HasFramebufferFetch ? 1 : 0, result->MaxFragmentSSBOs, result->FuseAuto ? 1 : 0);
        result->CaptureSpinUs = result->ResolveCaptureSpinUs(-1);
    }

    glGenBuffers(1, &result->YSpanSetupMemory);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, result->YSpanSetupMemory);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(SpanSetupY)*result->YSpanSetupCapacity, nullptr, GL_DYNAMIC_DRAW);
    
    glGenBuffers(1, &result->RenderPolygonMemory);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, result->RenderPolygonMemory);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*result->RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);

    glGenBuffers(1, &result->XSpanSetupMemory);
    glGenBuffers(1, &result->BinResultMemory);
    glGenBuffers(1, &result->FinalTileMemory);
    glGenBuffers(1, &result->YSpanIndicesTextureMemory);
    glGenBuffers(tilememoryLayer_Num, result->TileMemory);
    glGenBuffers(1, &result->WorkDescMemory);

    glGenTextures(1, &result->YSpanIndicesTexture);
    glGenTextures(1, &result->LowResFramebuffer);
    glBindTexture(GL_TEXTURE_2D, result->LowResFramebuffer);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8UI, 256, 192);

    glGenBuffers(1, &result->MetaUniformMemory);
    glBindBuffer(GL_UNIFORM_BUFFER, result->MetaUniformMemory);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(MetaUniform), nullptr, GL_DYNAMIC_DRAW);

    glGenSamplers(9, result->Samplers);
    for (u32 j = 0; j < 3; j++)
    {
        for (u32 i = 0; i < 3; i++)
        {
            const GLenum translateWrapMode[3] = {GL_CLAMP_TO_EDGE, GL_REPEAT, GL_MIRRORED_REPEAT};
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_WRAP_S, translateWrapMode[i]);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_WRAP_T, translateWrapMode[j]);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glSamplerParameteri(result->Samplers[i+j*3], GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
    }

    // init textures for the clear bitmap
    glGenTextures(2, result->ClearBitmapTex);
    for (int i = 0; i < 2; i++)
    {
        glBindTexture(GL_TEXTURE_2D, result->ClearBitmapTex[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R32UI, 256, 256, 0, GL_RED_INTEGER, GL_UNSIGNED_INT, nullptr);
    }

    result->Readback.Create();
    result->Readback.Allocate();

    glGenFramebuffers(1, &result->CaptureFrameBuffer);

    return result;
}

ComputeRenderer::~ComputeRenderer()
{
    // the renders since the last FUSE line, when Stop didn't log them
    if (FuseMode() != 0)
        LogFuse(true);
#ifdef MELONADE_DEBUG_TOOLS
    // its queries, while the context is still current
    Stats.reset();
    Hash3D.reset();
    Hash3DFull.reset();
    DepthCounter.reset();
#endif
    PaceFences.Drop();
    Texcache.Reset();

    // 0 is left out below, as a hardware buffer can't be shrunk
    const GLuint line0Buffer = Readback.Line0.Hardware ? 0 : Readback.Line0.ID;
    const GLuint earlyBuffer = Readback.Early.Hardware ? 0 : Readback.Early.ID;
    std::pair<GLint64, GLuint> buffers[] = {
        { 0, TileMemory[0] }, { 0, TileMemory[1] }, { 0, TileMemory[2] }, { 0, XSpanSetupMemory },
        { 0, FinalTileMemory }, { 0, WorkDescMemory }, { 0, BinResultMemory },
        { 0, YSpanIndicesTextureMemory }, { 0, YSpanSetupMemory }, { 0, RenderPolygonMemory },
        { 0, line0Buffer }, { 0, earlyBuffer }, { 0, MetaUniformMemory } };
    for (auto& [size, buffer] : buffers)
    {
        if (buffer == 0)
            continue;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glGetBufferParameteri64v(GL_SHADER_STORAGE_BUFFER, GL_BUFFER_SIZE, &size);
    }
    std::stable_sort(std::begin(buffers), std::end(buffers),
                     [](const auto& a, const auto& b) { return a.first > b.first; });
    for (const auto& [size, buffer] : buffers)
    {
        if (buffer == 0)
            continue;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 4, nullptr, GL_DYNAMIC_DRAW);
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
    glFinish();

    glDeleteBuffers(1, &YSpanSetupMemory);
    glDeleteBuffers(1, &RenderPolygonMemory);
    glDeleteBuffers(1, &XSpanSetupMemory);
    glDeleteBuffers(1, &BinResultMemory);
    glDeleteBuffers(tilememoryLayer_Num, TileMemory);
    glDeleteBuffers(1, &WorkDescMemory);
    glDeleteBuffers(1, &FinalTileMemory);
    glDeleteBuffers(1, &YSpanIndicesTextureMemory);
    glDeleteTextures(1, &YSpanIndicesTexture);
    // GPU::ComputeCheck's, if a check ran
    if (CheckScratch)
        glDeleteBuffers(1, &CheckScratch);
    if (ShaderCheckSetup)
        glDeleteProgram(ShaderCheckSetup);
    glDeleteTextures(1, &Framebuffer);
    glDeleteTextures(1, &KeptFramebuffer);
    glDeleteTextures(1, &SpareFramebuffer);
    glDeleteTextures(1, &LowResFramebuffer);
    glDeleteBuffers(1, &MetaUniformMemory);

    glDeleteSamplers(9, Samplers);
    glDeleteTextures(2, ClearBitmapTex);
    Readback.Delete();
    glDeleteFramebuffers(1, &CaptureFrameBuffer);

    DeleteShaders();
    DeleteSporkObjects();
    glDeleteProgram(ShaderWarmZero);
    for (GLuint buffer : { FuseStateBuffer, FuseCheckBuffer, FuseVariantBuffer, FuseCheckOut })
    {
        if (buffer)
            glDeleteBuffers(1, &buffer);
    }
    // the binaries in memory are only for compiles, and the file has every one a batch added
    OpenGL::ReleaseShaderCache();
}

int ComputeRenderer::ResolveCaptureSpinUs(int requested) const noexcept
{
    return requested >= 0 ? std::min(requested, 20000) : (IsTegra ? 0 : 6000);
}

void ComputeRenderer::Reset(GPU& gpu)
{
    // set before the first compile, which comes before the first RenderFrame
    UseShaderCache = gpu.ShaderCache;
    PreciseZWanted = gpu.PreciseDepth;
    SporkBatchDrawsWanted = gpu.SporkBatchDraws;
    SporkRowBinWanted = gpu.SporkRowBin;
    CaptureSpinUs = ResolveCaptureSpinUs(gpu.CaptureSpinUs);
    Readback.PickBuffers(gpu.CaptureBuffer);
    UpdateSporkMode(gpu);
    UpdateFuseMode(gpu);
    // Homebrew and no-cart have no rooms; DSiWare loads as a cart (MelonInstance::loadRom) so it has them.
    UseRooms = gpu.ComputeGrow && gpu.ComputeRooms;
    WarmEnabled = gpu.ComputeWarm;
    u32 gameCode = 0, headerCRC = 0;
    if (const NDSCart::CartCommon* cart = gpu.NDS.GetNDSCart())
    {
        const NDSHeader& header = cart->GetHeader();
        if (header.GameCodeAsU32() != 0 && memcmp(header.GameCode, "####", 4) != 0)
        {
            gameCode = header.GameCodeAsU32();
            headerCRC = header.HeaderCRC16;
        }
    }
    // With another cart and the renderer kept, the rooms in use are the last game's, so do not remember them.
    if ((gameCode != RoomGameCode || headerCRC != RoomHeaderCRC) && ScaleFactor != -1)
        RoomsKeyChanged = true;
    RoomGameCode = gameCode;
    RoomHeaderCRC = headerCRC;
    Texcache.Reset();
    TexcacheEmptied = true;
    // What the image was drawn with is gone, so draw the next frame whatever GPU3D says.
    ForceRender = true;
    // Held wings, hi-res capture copies and the filtered 2D map belong to the old scene.
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    ClearBitmapDirty = 0x3;
    DropEarlyCapture();
    PaceFences.Drop();
    ResetPace();
}

void ComputeRenderer::SavestateLoaded()
{
    CurGLCompositor.ResetWingHold();
    CurGLCompositor.ResetHiresCapture();
    CurGLCompositor.ResetFilter2D();
    CurGLCompositor.ResetShadow2D();
    // line 0 reads the low res image back again, as it did before the early readback
    DropEarlyCapture();
    ResetPace();
}

// the tile size for a scale: starting at 4.5x it doubles every time the scale doubles
static int TileSizeForScale(int scale)
{
    u8 TileScale = 2 * scale / 9;
    TileScale = GetMSBit(TileScale);
    TileScale <<= 1;
    TileScale += TileScale == 0;
    return std::min(8 * TileScale, 32);
}

// Binning covers whole coarse tile rows, so round a margined target up; the extra rows are not stored.
static int InternalHeightFor(int margin, int scale, int tileSize)
{
    int coarseTileH = (tileSize < 32 ? 4 : 6) * tileSize; // CoarseTileCountY tiles
    int height = 192 + 2 * margin;
    while ((height * scale) % coarseTileH != 0)
        height++;
    return height;
}

// Binning and the bin mask clear need whole tile groups, so round a wide target up; extra columns are not stored.
static int InternalWidthFor(int width, int margin, int scale, int tileSize)
{
    int coarseTileW = 8 * tileSize; // CoarseTileCountX tiles
    int clearLocalSize = tileSize < 32 ? 64 : 48; // ClearCoarseBinMaskLocalSize
    int tileLines = InternalHeightFor(margin, scale, tileSize) * scale / tileSize;
    while ((width * scale) % coarseTileW != 0 ||
           ((width * scale / tileSize) * tileLines) % clearLocalSize != 0)
        width++;
    return width;
}

// A DS 15-bit color as the programs' 6-bit channels, r | g << 8 | b << 16; a channel above 0 gets 1 more, so 31 becomes 63.
static u32 Color6(u32 color)
{
    u32 r = (color << 1) & 0x3E; if (r) r++;
    u32 g = (color >> 4) & 0x3E; if (g) g++;
    u32 b = (color >> 9) & 0x3E; if (b) b++;
    return r | (g << 8) | (b << 16);
}

// debug.melonade.computetile: the size it forces, 0 for none
static int ForcedTileSizeOf(const GPU& gpu)
{
    int size = gpu.ComputeTileSize;
    return (size == 8 || size == 16 || size == 32) ? size : 0;
}

// Tile size: the scale's pick or the forced one, with the work tiles fitting SortWork and the WorkDescs.
int ComputeRenderer::TileSizeFor(int width, int margin, int scale, int forced) const noexcept
{
    int tileSize = TileSizeForScale(scale);
    if (forced == 0 || forced == tileSize)
        return tileSize;
    if (MaxGroupThreads > 0 && forced * forced > MaxGroupThreads)
        return tileSize;

    s64 screenW = (s64)InternalWidthFor(width, margin, scale, forced) * scale;
    s64 maxWorkTiles = (screenW / forced) * (InternalHeightFor(margin, scale, forced) * scale / forced) * 16;
    return maxWorkTiles <= WorkTileLimitFor(MaxPolygonsFor(width, WideList)) ? forced : tileSize;
}

// a native target always fits here: the scale was already fitted to it (FitScale)
bool ComputeRenderer::TargetFits(int width, int scale) const noexcept
{
    return width == WideMelon::NativeWidth || BuffersFit(width, 0, scale);
}

// A margin on a wide target must fit the texture and viewport limits and BuffersFit's taller buffers.
bool ComputeRenderer::MarginFits(int width, int margin, int scale) const noexcept
{
    if (margin == 0)
        return true;
    if (MaxTargetHeight > 0 && (384 + 2 + 2 * margin) * scale > MaxTargetHeight)
        return false;
    return BuffersFit(width, margin, scale);
}

bool ComputeRenderer::ScaleFits(int scale) const noexcept
{
    if (MaxTargetHeight > 0 && (384 + 2) * scale > MaxTargetHeight)
        return false;
    int tileSize = TileSizeFor(WideMelon::NativeWidth, 0, scale, ForcedTileSize);
    if (MaxGroupThreads > 0 && tileSize * tileSize > MaxGroupThreads)
        return false;
    return BuffersFit(WideMelon::NativeWidth, 0, scale);
}

// as GLRenderer::FitScale
int ComputeRenderer::FitScale(int scale) const noexcept
{
    int fit = std::max(scale, 1);
    while (fit > 1 && !ScaleFits(fit))
        fit--;
    if (fit < scale)
        Platform::Log(Platform::LogLevel::Warn, "Compute renderer: %dx doesn't fit the GPU's limits (%dx%d textures, %d threads a group, %lld byte buffers), using %dx\n",
            scale, MaxTargetWidth, MaxTargetHeight, MaxGroupThreads, (long long)MaxBufferSize, fit);
    return fit;
}

bool ComputeRenderer::BuffersFit(int width, int margin, int scale) const noexcept
{
    if (MaxTargetWidth > 0 && width * scale > MaxTargetWidth)
        return false;

    // The biggest work buffer is a tile memory layer: 64 bytes per rounded-up pixel, twice that for OneTileBuffer.
    int tileSize = TileSizeFor(width, margin, scale, ForcedTileSize);
    s64 screenW = (s64)InternalWidthFor(width, margin, scale, tileSize) * scale;
    s64 screenH = (s64)InternalHeightFor(margin, scale, tileSize) * scale;
    s64 largestBuffer = 64 * screenW * screenH;

    // WorkDescs keep a work tile index in 21 bits (20 with wide lists); SortWork groups cap at 65535 on X.
    s64 maxWorkTiles = (screenW / tileSize) * (screenH / tileSize) * 16;
    if (maxWorkTiles > WorkTileLimitFor(MaxPolygonsFor(width, WideList)))
        return false;
    // the sizes are passed to glBufferData as int
    if (largestBuffer > INT32_MAX)
        return false;
    return MaxBufferSize <= 0 || largestBuffer <= MaxBufferSize;
}

// TargetFits is true for the native width, so only a wide width that does not fit is logged.
int ComputeRenderer::ResolveViewWidth(int width, int scale) noexcept
{
    bool fits = TargetFits(width, scale);
    if (!fits)
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: %dx%d does not fit in %d or its buffers in %lld bytes, using native width\n",
            width, scale, MaxTargetWidth, (long long)MaxBufferSize);
    return ResolveWideViewWidth(width, fits, CurGLCompositor);
}

int ComputeRenderer::ResolveViewMargin(int margin, int width, int scale) noexcept
{
    margin = WideMelon::SanitizeMargin(margin, width);
    if (!MarginFits(width, margin, scale))
    {
        Platform::Log(Platform::LogLevel::Warn, "WideMelon: a margin of %d at %dx%d does not fit in %d rows or its buffers in %lld bytes, using none\n",
            margin, width, scale, MaxTargetHeight, (long long)MaxBufferSize);
        return 0;
    }
    return margin;
}

void ComputeRenderer::SetViewWidth(int width) noexcept
{
    RequestedViewWidth = WideMelon::SanitizeWidth(width);

    // The scale decides whether it fits; otherwise the first SetRenderSettings resolves it, margin with the width.
    if (ScaleFactor > 0)
    {
        ViewWidth = ResolveViewWidth(RequestedViewWidth, ScaleFactor);
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
        ResolveViewShift();
    }
}

void ComputeRenderer::SetViewMargin(int margin) noexcept
{
    RequestedViewMargin = std::clamp(margin, 0, WideMelon::MaxMargin);
    if (ScaleFactor > 0)
    {
        ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, ScaleFactor);
        ResolveViewShift();
    }
}

void ComputeRenderer::SetViewShift(int x, int y) noexcept
{
    RequestedViewShiftX = std::clamp(x, -WideMelon::MaxWidth, WideMelon::MaxWidth);
    RequestedViewShiftY = std::clamp(y, -WideMelon::MaxMargin, WideMelon::MaxMargin);
    ResolveViewShift();
}

// as GLRenderer's: the shift asked for, within the view's columns and rows on each side
void ComputeRenderer::ResolveViewShift() noexcept
{
    ViewShiftX = WideMelon::ClampShift(RequestedViewShiftX, (ViewWidth - WideMelon::NativeWidth) / 2);
    ViewShiftY = WideMelon::ClampShift(RequestedViewShiftY, ViewMargin);
}

void ComputeRenderer::SetRenderSettings(const GPU& gpu, int scale, bool highResolutionCoordinates)
{
    // first, as what fits goes by it, and so do the programs
    WideList = WantsWideList(gpu);
    scale = FitScale(scale);
    ViewWidth = ResolveViewWidth(RequestedViewWidth, scale);
    ViewMargin = ResolveViewMargin(RequestedViewMargin, ViewWidth, scale);
    ResolveViewShift();

    // A new renderer has no polygons yet, so it starts at the view width and compiles its shaders once.
    int targetWidth = ScaleFactor == -1 ? ViewWidth : TargetWidth;
    if (!TargetFits(targetWidth, scale))
        targetWidth = ViewWidth;
    int targetMargin = WideMelon::SanitizeMargin(ScaleFactor == -1 ? ViewMargin : TargetMargin, targetWidth);
    if (!MarginFits(targetWidth, targetMargin, scale))
        targetMargin = MarginFits(targetWidth, ViewMargin, scale) ? WideMelon::SanitizeMargin(ViewMargin, targetWidth) : 0;

    // Shaders and work buffers depend only on the scale and target width, not on every settings change.
    if (scale == ScaleFactor && targetWidth == TargetWidth && targetMargin == TargetMargin)
    {
        if (highResolutionCoordinates != HiresCoordinates)
        {
            HiresCoordinates = highResolutionCoordinates;
            ForceRender = true;
        }
        return;
    }

    // A SporkGL change goes through here, since without new targets its steps compile in RenderFrame.
    UpdateSporkMode(gpu);
    // and a computefuse change, which decides whether ResizeTargets allocates tile memory
    UpdateFuseMode(gpu);
    const bool isNew = ScaleFactor == -1;
    ResizeTargets(scale, highResolutionCoordinates, targetWidth, targetMargin,
        WideMelon::ClampShift(isNew ? ViewShiftX : TargetShiftX, (targetWidth - WideMelon::NativeWidth) / 2),
        WideMelon::ClampShift(isNew ? ViewShiftY : TargetShiftY, targetMargin));
}

// GPU::OutputCap: the targets stay as they are, only the compositor's output follows the need
void ComputeRenderer::SetOutputNeed(const GPU& gpu, int frontendNeed) noexcept
{
    // first, so a cap that starts here builds GPU::OutputCap3D's programs (and the capture pass's) along with the exact one
    CurGLCompositor.SetOutputCap3D(gpu);

    int need = CurGLCompositor.OutputNeed(gpu, frontendNeed);
    bool anyRatio = CurGLCompositor.OutputAnyRatio(gpu);
    if (need != OutputNeed || anyRatio != OutputAnyRatio)
    {
        OutputNeed = need;
        OutputAnyRatio = anyRatio;
        // before the targets' first setup, that one caps it
        if (ScaleFactor > 0)
            CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(ScaleFactor, need, anyRatio), ScaleFactor, TargetWidth, TargetMargin,
                                              TargetShiftX, TargetShiftY);
    }

    // debug: a line when the cap's outcome or its reason changes
    CurGLCompositor.LogOutputCap(gpu, frontendNeed);
}

void ComputeRenderer::SetColorDither(bool dither) noexcept
{
    if (dither != ColorDither)
    {
        ColorDither = dither;
        ForceRender = true;
    }
}

// The targets as they are, with the DS screen at another place in them.
void ComputeRenderer::SetTargetShift(int x, int y) noexcept
{
    if (x == TargetShiftX && y == TargetShiftY)
        return;
    TargetShiftX = x;
    TargetShiftY = y;
    CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(ScaleFactor, OutputNeed, OutputAnyRatio), ScaleFactor, TargetWidth, TargetMargin,
                                      TargetShiftX, TargetShiftY);
    // the image is of the last place, so the next frame has to be drawn even if it's the same
    ForceRender = true;
}

void ComputeRenderer::ResizeTargets(int scale, bool highResolutionCoordinates, int targetWidth, int targetMargin, int targetShiftX, int targetShiftY)
{
#ifdef MELONADE_DEBUG_TOOLS
    // HASH3DF's ring is a few full images, so it doesn't stay once the switch is off
    if (!Hash3DFullOn && Hash3DFull)
    {
        Hash3DFull->DropPending("off");
        Hash3DFull.reset();
    }
#endif
    CurGLCompositor.SetRenderSettings(GLCompositor::CappedScale(scale, OutputNeed, OutputAnyRatio), scale, targetWidth, targetMargin,
                                      targetShiftX, targetShiftY);

    ScaleFactor = scale;
    TargetWidth = targetWidth;
    TargetMargin = targetMargin;
    TargetShiftX = targetShiftX;
    TargetShiftY = targetShiftY;
    OutputHeight = (192 + 2 * TargetMargin) * ScaleFactor;

    TileSize = TileSizeFor(TargetWidth, TargetMargin, ScaleFactor, ForcedTileSize);
    if (ForcedTileSize != 0 && TileSize != ForcedTileSize && !TileFallbackLogged)
    {
        TileFallbackLogged = true;
        Platform::Log(Platform::LogLevel::Warn, "Compute: %d px tiles can't work at %dx%d (%d threads a group at most), using %d px\n",
            ForcedTileSize, TargetWidth, ScaleFactor, MaxGroupThreads, TileSize);
    }

    CoarseTileCountY = TileSize < 32 ? 4 : 6;
    ClearCoarseBinMaskLocalSize = TileSize < 32 ? 64 : 48;
    CoarseTileArea = CoarseTileCountX * CoarseTileCountY;
    CoarseTileW = CoarseTileCountX * TileSize;
    CoarseTileH = CoarseTileCountY * TileSize;

    ScreenWidth = InternalWidthFor(TargetWidth, TargetMargin, ScaleFactor, TileSize) * ScaleFactor;
    // 192 x scale without a margin
    ScreenHeight = InternalHeightFor(TargetMargin, ScaleFactor, TileSize) * ScaleFactor;

    TilesPerLine = ScreenWidth/TileSize;
    TileLines = ScreenHeight/TileSize;

    HiresCoordinates = highResolutionCoordinates;

    // WideMelon's wide list doubles the polygons, so bin masks and Y spans double and the work tile index is 20 bits.
    MaxPolygons = MaxPolygonsFor(TargetWidth, WideList);
    BinStride = MaxPolygons/32;
    CoarseBinStride = BinStride/32;
    YSpanSetupLimit = MaxPolygons == (int)PolygonRAMSize ? MaxYSpanSetups : (int)NativeVertexRAMSize*2;
    if (YSpanSetupLimit != YSpanSetupCapacity)
    {
        YSpanSetupCapacity = YSpanSetupLimit;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, YSpanSetupMemory);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(SpanSetupY)*YSpanSetupCapacity, nullptr, GL_DYNAMIC_DRAW);
    }
    if (MaxPolygons != RenderPolygonCapacity)
    {
        RenderPolygonCapacity = MaxPolygons;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, RenderPolygonMemory);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);
    }

    MaxWorkTiles = (int)std::min<s64>((s64)TilesPerLine*TileLines*16, WorkTileLimit());

    // the tile memory's layout, which the shaders compiled after this are built for
    TileLayers = TileLayersFor(OptMask);
    // Another size of a wide target keeps the programs, except SporkGL's, whose batch also makes its targets.
    const bool wide = TargetWidth != WideMelon::NativeWidth;
    const ProgramConfig config {ScaleFactor, TileSize, MaxPolygons, TileLayers, OptMask & ComputeOpt_Shaders, BinMode, CalcMode, FlatMode,
        SetupSSBO, PreciseZWanted, wide};
    if (!wide || config != BuiltFor || NeedsShaderCompile() || MissingPrograms != 0 || (SporkWanted != 0 && !SporkFailed))
    {
        DeleteShaders();
        ShaderStepIdx = 0;
        BuiltFor = config;
    }
#ifdef MELONADE_DEBUG_TOOLS
    // the only way to tell that one buffer fell back to two
    Platform::Log(Platform::LogLevel::Info, "COMPTILES buffers=%d opt=%d scale=%d tile=%d maxblock=%lld\n",
        TileLayers, OptMask, ScaleFactor, TileSize, (long long)MaxBufferSize);
#endif

    // Tile memory starts at 6 of 16 layers per tile and grows in GrowWorkBuffers, or at a remembered room if the game grew past it.
    GrowRetryIn = GrowRetryWait = 0;
    AllocRetryIn = AllocRetryWait = 0;
    int maxYSpanIndices = 64*MaxPolygons * ScaleFactor;
    YSpanIndices.resize(maxYSpanIndices);
    int startSpans = maxYSpanIndices / 16;
    int roomTiles = 0, roomSpans = 0;
    bool roomsFound = UseRooms && ComputeWorkRooms::Find(RoomKey(), roomTiles, roomSpans);
    RememberedWorkTiles = roomsFound ? roomTiles : 0;
    // Allocate the rooms last, as the biggest, so a remembered room never starves the other buffers.
    ShrinkWorkBuffers();

    // SporkGL mode: the work buffers get storage at the first render its passes draw; Compute mode does not check.
    const bool deferWork = DefersComputeWork();
    if (deferWork)
        FreeComputeWork();
    else
        ComputeWorkAlloc = AllocComputeBuffers(false);

    // Keep nothing here: a kept frame lives only until the Blit, and KeepFrameForBlit refuses a resizing render.
    glDeleteTextures(1, &KeptFramebuffer);
    glDeleteTextures(1, &SpareFramebuffer);
    KeptFramebuffer = SpareFramebuffer = 0;
    DropEarlyCapture();
    PaceFences.Drop();

    if (Framebuffer != 0)
        glDeleteTextures(1, &Framebuffer);
    glGenTextures(1, &Framebuffer);
    glBindTexture(GL_TEXTURE_2D, Framebuffer);
    // only the real width and height, the wide compositor clips its 3D reads to the texture's size
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TargetWidth * ScaleFactor, OutputHeight);
    // it's empty, so the next frame has to fill it even if it's the same
    ForceRender = true;

    s64 allocStart = SteadyNowNs();
    if (!deferWork && !FuseSkipsTileMemory())
        AllocStartTileMemory();
    else if (FuseSkipsTileMemory())
        StubTileMemory();
    s64 tileAllocNs = SteadyNowNs() - allocStart;

    // GPU span indices start at a 16th (33k spans at 4x) or the remembered room; polygon setup still stops at maxYSpanIndices.
    allocStart = SteadyNowNs();
    if (!(roomsFound && roomSpans > startSpans && AllocXSpans(std::min(roomSpans, maxYSpanIndices))))
        AllocXSpans(startSpans);
    s64 spanAllocNs = SteadyNowNs() - allocStart;
    // the rooms are this key's from here on (see Reset)
    RoomsKeyChanged = false;
    // Programs for these targets compile after this, so the buffers are written at the next RenderFrame (Warm).
    WarmPending = true;
    SporkMemPending = true;

#ifdef MELONADE_DEBUG_TOOLS
    char code[5] = {};
    memcpy(code, &RoomGameCode, 4);
    Platform::Log(Platform::LogLevel::Info, "COMPROOMS game=%s crc=%04x scale=%d width=%d tile=%d layers=%d use=%d found=%d remembered=%d/%d start worktiles=%d xspans=%d of %d/%d ms=%.1f/%.1f\n",
        RoomGameCode ? code : "none", RoomHeaderCRC, ScaleFactor, TargetWidth, TileSize, TileLayers, UseRooms ? 1 : 0, roomsFound ? 1 : 0,
        roomTiles, roomSpans, WorkTileRoom, XSpanRoom, MaxWorkTiles, maxYSpanIndices, tileAllocNs / 1e6, spanAllocNs / 1e6);
#else
    (void)tileAllocNs;
    (void)spanAllocNs;
#endif
}

void ComputeRenderer::VCount144(GPU& gpu)
{

}

void ComputeRenderer::SetupAttrs(SpanSetupY* span, Polygon* poly, int from, int to)
{
    span->Z0 = poly->FinalZ[from];
    span->W0 = poly->FinalW[from];
    span->Z1 = poly->FinalZ[to];
    span->W1 = poly->FinalW[to];
    span->ColorR0 = poly->Vertices[from]->FinalColor[0];
    span->ColorG0 = poly->Vertices[from]->FinalColor[1];
    span->ColorB0 = poly->Vertices[from]->FinalColor[2];
    span->ColorR1 = poly->Vertices[to]->FinalColor[0];
    span->ColorG1 = poly->Vertices[to]->FinalColor[1];
    span->ColorB1 = poly->Vertices[to]->FinalColor[2];
    span->TexcoordU0 = poly->Vertices[from]->TexCoords[0];
    span->TexcoordV0 = poly->Vertices[from]->TexCoords[1];
    span->TexcoordU1 = poly->Vertices[to]->TexCoords[0];
    span->TexcoordV1 = poly->Vertices[to]->TexCoords[1];
}

void ComputeRenderer::SetupYSpanDummy(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int vertex, int side, s32 positions[10][2])
{
    s32 x0 = positions[vertex][0];
    if (side)
    {
        span->DxInitial = -0x40000;
        x0--;
    }
    else
    {
        span->DxInitial = 0;
    }

    span->X0 = span->X1 = x0;
    span->XMin = x0;
    span->XMax = x0;
    span->Y0 = span->Y1 = positions[vertex][1];

    if (span->XMin < rp->XMin)
    {
        rp->XMin = span->XMin;
        rp->XMinY = span->Y0;
    }
    if (span->XMax > rp->XMax)
    {
        rp->XMax = span->XMax;
        rp->XMaxY = span->Y0;
    }

    span->Increment = 0;

    span->I0 = span->I1 = span->IRecip = 0;
    span->Linear = true;

    span->XCovIncr = 0;

    span->IsDummy = true;

    SetupAttrs(span, poly, vertex, vertex);
}

void ComputeRenderer::SetupYSpan(RenderPolygon* rp, SpanSetupY* span, Polygon* poly, int from, int to, int side, s32 positions[10][2])
{
    span->X0 = positions[from][0];
    span->X1 = positions[to][0];
    span->Y0 = positions[from][1];
    span->Y1 = positions[to][1];

    SetupAttrs(span, poly, from, to);

    s32 minXY, maxXY;
    bool negative = false;
    if (span->X1 > span->X0)
    {
        span->XMin = span->X0;
        span->XMax = span->X1-1;

        minXY = span->Y0;
        maxXY = span->Y1;
    }
    else if (span->X1 < span->X0)
    {
        span->XMin = span->X1;
        span->XMax = span->X0-1;
        negative = true;

        minXY = span->Y1;
        maxXY = span->Y0;
    }
    else
    {
        span->XMin = span->X0;
        if (side) span->XMin--;
        span->XMax = span->XMin;

        // doesn't matter for completely vertical slope
        minXY = span->Y0;
        maxXY = span->Y0;
    }

    if (span->XMin < rp->XMin)
    {
        rp->XMin = span->XMin;
        rp->XMinY = minXY;
    }
    if (span->XMax > rp->XMax)
    {
        rp->XMax = span->XMax;
        rp->XMaxY = maxXY;
    }

    span->IsDummy = false;

    s32 xlen = span->XMax+1 - span->XMin;
    s32 ylen = span->Y1 - span->Y0;

    // slope increment has a 18-bit fractional part
    // note: for some reason, x/y isn't calculated directly,
    // instead, 1/y is calculated and then multiplied by x
    // TODO: this is still not perfect (see for example x=169 y=33)
    if (ylen == 0)
    {
        span->Increment = 0;
    }
    else if (ylen == xlen)
    {
        span->Increment = 0x40000;
    }
    else
    {
        s32 yrecip = (1<<18) / ylen;
        span->Increment = (span->X1-span->X0) * yrecip;
        if (span->Increment < 0) span->Increment = -span->Increment;
    }

    bool xMajor = (span->Increment > 0x40000);

    if (side)
    {
        // right

        if (xMajor)
            span->DxInitial = negative ? (0x20000 + 0x40000) : (span->Increment - 0x20000);
        else if (span->Increment != 0)
            span->DxInitial = negative ? 0x40000 : 0;
        else
            span->DxInitial = -0x40000;
    }
    else
    {
        // left

        if (xMajor)
            span->DxInitial = negative ? ((span->Increment - 0x20000) + 0x40000) : 0x20000;
        else if (span->Increment != 0)
            span->DxInitial = negative ? 0x40000 : 0;
        else
            span->DxInitial = 0;
    }

    if (xMajor)
    {
        if (side)
        {
            span->I0 = span->X0 - 1;
            span->I1 = span->X1 - 1;
        }
        else
        {
            span->I0 = span->X0;
            span->I1 = span->X1;
        }

        // used for calculating AA coverage
        span->XCovIncr = (ylen << 10) / xlen;
    }
    else
    {
        span->I0 = span->Y0;
        span->I1 = span->Y1;
    }

    if (span->I0 != span->I1)
        span->IRecip = (1<<30) / (span->I1 - span->I0);
    else
        span->IRecip = 0;

    span->Linear = (span->W0 == span->W1) && !(span->W0 & 0x7E) && !(span->W1 & 0x7E);

    if ((span->W0 & 0x1) && !(span->W1 & 0x1))
    {
        span->W0n = (span->W0 - 1) >> 1;
        span->W0d = (span->W0 + 1) >> 1;
        span->W1d = span->W1 >> 1;
    }
    else
    {
        span->W0n = span->W0 >> 1;
        span->W0d = span->W0 >> 1;
        span->W1d = span->W1 >> 1;
    }
}

/*
    Antialiasing
    W-Buffer
    With Texture
    0
    1, 3
    2
    without Texture
    2
    0, 1, 3

    => 20 Shader + 1x Shadow Mask
*/

// wide views always go through the hi-res position, which GPU3D already placed on the wide target
s32 ComputeRenderer::WideVertexX(s32 hiresx) const
{
    s32 x = std::max(hiresx + WideXAdjust, 0);
    return HiresCoordinates ? (x * ScaleFactor) >> 4 : (x >> 4) * ScaleFactor;
}

// and Y with a margin, on the target's rows, which start TargetMargin rows above DS line 0
s32 ComputeRenderer::WideVertexY(s32 hiresy) const
{
    s32 y = std::max(hiresy + WideYAdjust, 0);
    return HiresCoordinates ? (y * ScaleFactor) >> 4 : (y >> 4) * ScaleFactor;
}

// ComputePace drops finished fences in order and logs once a second; a failed poll counts as done.
void ComputeRenderer::UpdatePace(const GPU& gpu) noexcept
{
    if (gpu.ComputePace == 0)
    {
        PaceFences.Drop();
        return;
    }

    // its fences never go stale, so the poll needs no time
    PaceFences.PollDone(0);
    PaceLog.MaxPending = std::max(PaceLog.MaxPending, PaceFences.Count);

    // Debug only (computepace): once a second, renders submitted, skipped, kept, redraws, waits and timeouts.
    if (!gpu.ComputePaceLog)
        return;
    s64 now = SteadyNowNs();
    if (PaceLog.StartNs == 0)
        PaceLog.StartNs = now;
    if (now - PaceLog.StartNs >= 1000000000)
    {
        Platform::Log(Platform::LogLevel::Info, "COMPPACE mode=%d renders=%u skipped=%u kept=%u redraws=%u waits=%u "
            "wait_ms=%.1f timeouts=%u maxpending=%d\n",
            gpu.ComputePace, PaceLog.Renders, PaceLog.Skipped, PaceLog.Kept, PaceLog.Redraws, PaceLog.Waits,
            PaceLog.WaitNs / 1e6, PaceLog.Timeouts, PaceLog.MaxPending);
        PaceLog = {};
        PaceLog.StartNs = now;
    }
}

// GPU::ComputePace: holds the emulator thread until at most one earlier render is unfinished, sleeping 100 ms at most.
void ComputeRenderer::WaitForPace() noexcept
{
    s64 start = SteadyNowNs();
    s64 deadline = start + 100000000;
    PaceLog.Waits++;
    u32 stale = 0;
    if (!PaceFences.WaitUntilOneLeft(deadline, stale))
        PaceLog.Timeouts++;
    PaceLog.WaitNs += SteadyNowNs() - start;
}

// A render cannot be left out if a capture may read it, targets or settings changed, HalfCamera needs it, or it is 0.5 s old.
bool ComputeRenderer::CanSkipForPace(const GPU& gpu, bool keep, bool captured) const noexcept
{
    return AdaptiveSkipWhy(gpu, keep, captured) == 0;
}

// The failing guards of CanSkipForPace as AdaptiveWhy_* bits: the shared guards and ForceRender.
u32 ComputeRenderer::AdaptiveSkipWhy(const GPU& gpu, bool keep, bool captured) const noexcept
{
    bool halfCamIdle = gpu.GPU3D.GetHalfCamera() == 0
        || ((OptMask & ComputeOpt_HalfCamPace) && gpu.GPU3D.CanHalfCameraSkipRender());
    u32 why = AdaptiveSharedWhy(gpu.VCount, PaceRedraw, keep, captured, gpu.GPU2D_A.CaptureCnt, halfCamIdle,
        SteadyNowNs() - PaceRenderNs);
    if (ForceRender)
        why |= 1u << AdaptiveWhy_Force;
    return why;
}

// Draw a left-out render after all, from the 3D state latched at VBlank and line 215's textures.
void ComputeRenderer::RedrawSkippedFrame(GPU& gpu)
{
    if (!PaceStale)
        return;

    PaceRedraw = true;
    RenderFrame(gpu);
    PaceRedraw = false;
}

// Reset or savestate load: no scene to redraw, so the next render is drawn.
void ComputeRenderer::ResetPace() noexcept
{
    if (PaceStale)
        ForceRender = true;
    PaceStale = false;
    CapturedSinceRender = false;
    Cadence.Reset();
}

// Compute's passes from the clears to DepthBlend; returns whether the render is W-buffered.
bool ComputeRenderer::DrawCompute(GPU& gpu, int numPolygons, u32 numVariants, int numSetupIndices, int numYSpans,
    const Variant* variants, const u32* variantTileBound, u32 totalTileBound)
{
    // the GPU timers (GPU::ComputeTimers): each pass runs up to the next BeginGPUTimer
    BeginGPUTimer(ComputePass::Clear);
    UseProgram(ShaderClearCoarseBinMask);
    glDispatchCompute(TilesPerLine*TileLines/ClearCoarseBinMaskLocalSize, 1, 1);

    bool wbuffer = false;
    if (numYSpans > 0)
    {
        wbuffer = gpu.GPU3D.RenderPolygonRAM[0]->WBuffer;

        const bool directDispatch = gpu.ComputeDirectDispatch;
        const GLbitfield commandBarrier = directDispatch ? 0 : GL_COMMAND_BARRIER_BIT;

        UseProgram(ShaderClearIndirectWorkCount);
        glDispatchCompute((numVariants+31)/32, 1, 1);

        // calculate x-spans
        BeginGPUTimer(ComputePass::Interp);
        glBindImageTexture(0, YSpanIndicesTexture, 0, GL_FALSE, 0, GL_READ_ONLY, GL_RGBA16UI);
        // ComputeSSBO: the same buffer as a storage buffer; binding 3 is rebound before Rasterise.
        if (SetupSSBO)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 3, YSpanIndicesTextureMemory);
        UseProgram(ShaderInterpXSpans[wbuffer]);
        glDispatchCompute((numSetupIndices + 31) / 32, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // bin polygons
        BeginGPUTimer(ComputePass::Bin);
        UseProgram(ShaderBinCombined);
        glDispatchCompute(((numPolygons + 31) / 32), ScreenWidth/CoarseTileW, ScreenHeight/CoarseTileH);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // calculate list offsets
        BeginGPUTimer(ComputePass::Offs);
        UseProgram(ShaderCalculateWorkListOffset);
        glDispatchCompute((numVariants + 31) / 32, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        // sort shader work
        BeginGPUTimer(ComputePass::Sort);
        UseProgram(ShaderSortWork);
        if (directDispatch)
        {
            // A thread per work tile; binning stops at MaxWorkTiles (TargetFits caps it at 65535 groups).
            u32 sortCount = std::min(totalTileBound, (u32)MaxWorkTiles);
            glDispatchCompute(std::max((sortCount + 31) / 32, 1u), 1, 1);
        }
        else
        {
            glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, BinResultMemory);
            glDispatchComputeIndirect(offsetof(BinResultHeader, SortWorkWorkCount));
        }
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | commandBarrier);

        SLOW_LAP(Bin);
        // one timer over every variant's dispatch
        BeginGPUTimer(ComputePass::Rast);
        glActiveTexture(GL_TEXTURE0);

        for (int i = 0; i < TileLayers; i++)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2+i, TileMemory[i]);

        // rasterise
        {
            bool highLightMode = gpu.GPU3D.RenderDispCnt & (1<<1);

            GLuint shadersNoTexture[] =
            {
                ShaderRasteriseNoTexture[wbuffer],
                ShaderRasteriseNoTexture[wbuffer],
                highLightMode
                    ? ShaderRasteriseNoTextureHighlight[wbuffer]
                    : ShaderRasteriseNoTextureToon[wbuffer],
                ShaderRasteriseNoTexture[wbuffer],
                ShaderRasteriseShadowMask[wbuffer]
            };
            GLuint shadersUseTexture[] =
            {
                ShaderRasteriseUseTextureModulate[wbuffer],
                ShaderRasteriseUseTextureDecal[wbuffer],
                highLightMode
                    ? ShaderRasteriseUseTextureHighlight[wbuffer]
                    : ShaderRasteriseUseTextureToon[wbuffer],
                ShaderRasteriseUseTextureDecal[wbuffer],
                ShaderRasteriseShadowMask[wbuffer]
            };

            GLuint prevShader = 0;
            s32 prevTexture = 0, prevSampler = 0;
            for (int i = 0; i < numVariants; i++)
            {
                GLuint shader = 0;
                if (variants[i].Texture == 0)
                {
                    shader = shadersNoTexture[variants[i].BlendMode];
                }
                else
                {
                    shader = shadersUseTexture[variants[i].BlendMode];
                    if (variants[i].Texture != prevTexture)
                    {
                        glBindTexture(GL_TEXTURE_2D_ARRAY, variants[i].Texture);
                        prevTexture = variants[i].Texture;
                    }
                    if (variants[i].Sampler != prevSampler)
                    {
                        glBindSampler(0, variants[i].Sampler);
                        prevSampler = variants[i].Sampler;
                    }
                }
                assert(shader != 0);
                if (shader != prevShader)
                {
                    UseProgram(shader);
                    prevShader = shader;
                }

                glUniform1ui(UniformIdxCurVariant, i);
                glUniform1ui(UniformIdxColorDither, ColorDither ? 1 : 0);
                // OptSmall: drop the texcoords' 4 fraction bits here, not in the shader; sizes are powers of two.
                float texcoordScale = (OptMask & ComputeOpt_Small) ? 1.f / 16.f : 1.f;
                glUniform2f(UniformIdxTextureSize, texcoordScale / variants[i].Width, texcoordScale / variants[i].Height);
                if (directDispatch)
                {
                    // A group per work tile, split across Y and Z; at least one so the shader loop covers the variant.
                    u32 groups = std::clamp(variantTileBound[i], 1u, (u32)MaxWorkTiles);
                    u32 chunks = (groups + 65534) / 65535;
                    glDispatchCompute(1, chunks, (groups + chunks - 1) / chunks);
                }
                else
                {
                    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, BinResultMemory);
                    glDispatchComputeIndirect(offsetof(BinResultHeader, VariantWorkCount) + i*4*4);
                }
            }
        }
    }
    else
    {
        for (int i = 0; i < TileLayers; i++)
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2+i, TileMemory[i]);
    }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    SLOW_LAP(Rast);

    BeginGPUTimer(ComputePass::Depth);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[0]);
    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[1]);
    glActiveTexture(GL_TEXTURE0);

    // compose final image
#ifdef MELONADE_DEBUG_TOOLS
    if (DepthCounter)
        DepthCounter->Ring.BeginFrame(ComputeDepthCounter::Binding, ScreenWidth * ScreenHeight);
#endif
    UseProgram(ShaderDepthBlend[wbuffer]);
    glDispatchCompute(ScreenWidth/TileSize, ScreenHeight/TileSize, 1);
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
#ifdef MELONADE_DEBUG_TOOLS
    if (DepthCounter)
        DepthCounter->Ring.EndFrame();
#endif
    return wbuffer;
}

// The final pass into the image and the low-res one, from ResultValue or SporkGL's targets.
void ComputeRenderer::RunFinalPass(const GPU& gpu, bool spork)
{
    BeginGPUTimer(ComputePass::Final);
    glBindImageTexture(0, Framebuffer, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    glBindImageTexture(1, LowResFramebuffer, 0, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8UI);
    u32 finalPassShader = 0;
    if (gpu.GPU3D.RenderDispCnt & (1<<4))
        finalPassShader |= 0x4;
    if (gpu.GPU3D.RenderDispCnt & (1<<7))
        finalPassShader |= 0x2;
    // GPU::GLEdgeMark 0 (the app's "Edge marking" setting off) leaves edge marking out here too
    if ((gpu.GPU3D.RenderDispCnt & (1<<5)) && gpu.GLEdgeMark != 0)
        finalPassShader |= 0x1;
    
    if (spork)
    {
        // the same final pass, reading SporkGL's targets instead of ResultValue
        BindSporkTextures();
        UseProgram(ShaderSporkFinal[finalPassShader]);
    }
    else
        UseProgram(ShaderFinalPass[finalPassShader]);
    glDispatchCompute(ScreenWidth/32, ScreenHeight, 1);
    // the compositor reads the 3D image with texelFetch, and capture reads the low res one with glReadPixels
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_TEXTURE_FETCH_BARRIER_BIT | GL_FRAMEBUFFER_BARRIER_BIT);
    SLOW_LAP(Final);
}

// The switches the targets and programs are built for; a change resizes the targets, which drops the kept frame, and compiles.
void ComputeRenderer::ReadSwitchesAndResize(GPU& gpu, bool& keep)
{
    // Targets match the polygons drawn here; shaders for a new width compile right here.
    ForcedTileSize = ForcedTileSizeOf(gpu);
    // ComputeOpt bits are shader defines, so a change recompiles like a new target; bit 8 needs bit 7.
    int optMask = gpu.ComputeOpt & ComputeOpt_All;
    if (!(optMask & ComputeOpt_PackAttr))
        optMask &= ~ComputeOpt_OneTileBuffer;
    bool optChanged = ((optMask ^ OptMask) & ComputeOpt_Shaders) != 0 || TileLayersFor(optMask) != TileLayers;
    OptMask = optMask;
    // ComputeBin, ComputeSSBO, ComputeCalc and ComputeFlat are shader defines and recompile the same way.
    int binMode = std::clamp(gpu.ComputeBin, 0, 3);
    int calcMode = std::clamp(gpu.ComputeCalc, 0, 1);
    int flatMode = std::clamp(gpu.ComputeFlat, 0, 1);
    if (binMode != BinMode || gpu.ComputeSSBO != SetupSSBO || calcMode != CalcMode || flatMode != FlatMode)
    {
        BinMode = binMode;
        SetupSSBO = gpu.ComputeSSBO;
        CalcMode = calcMode;
        FlatMode = flatMode;
        optChanged = true;
    }
    // PreciseDepth is read here, not from the polygons, so a loaded state does not compile twice.
    PreciseZWanted = gpu.PreciseDepth;
    if (PreciseZWanted != PreciseZ)
        optChanged = true;
    // ComputeOpt_SwapSkip: GPU3D compares each swap's scene with the last one from the next VBlank on.
    gpu.GPU3D.SceneRepeatCheck = (OptMask & ComputeOpt_SwapSkip) != 0;
    WideList = WantsWideList(gpu);
    // Read GPU::SporkGL first: the resize and the batch's first step go by it.
    UpdateSporkMode(gpu);
    UpdateFuseMode(gpu);
    // SporkGL on: drop Compute's work buffers before SporkGL's targets exist so both are not held at once.
    if (ComputeWorkFreeAsked)
    {
        ComputeWorkFreeAsked = false;
        if (DefersComputeWork() && ComputeWorkAlloc)
            FreeComputeWork();
    }
    int targetWidth = FrameTargetWidth(gpu);
    int targetMargin = FrameTargetMargin(gpu, targetWidth);
    int targetShiftX = FrameTargetShiftX(gpu, targetWidth), targetShiftY = FrameTargetShiftY(gpu, targetMargin);
    if (targetWidth != TargetWidth || targetMargin != TargetMargin
        || TileSizeFor(targetWidth, targetMargin, ScaleFactor, ForcedTileSize) != TileSize || optChanged
        || MaxPolygonsFor(targetWidth, WideList) != MaxPolygons)
    {
        keep = false;
        ResizeTargets(ScaleFactor, HiresCoordinates, targetWidth, targetMargin, targetShiftX, targetShiftY);
        int current, count;
        while (NeedsShaderCompile())
            ShaderCompileStep(current, count);
    }
    SetTargetShift(targetShiftX, targetShiftY);
    if (NeedsShaderCompile())
    {
        int current, count;
        while (NeedsShaderCompile())
            ShaderCompileStep(current, count);
    }
    SLOW_LAP(Resize);
}

// Whether this render is drawn: not when it is identical, or adaptive 3D or ComputePace leaves it out; may wait for the pace.
bool ComputeRenderer::DecideRender(GPU& gpu, bool keep, bool captured, u8& clrBitmapDirty)
{
    bool identical = gpu.GPU3D.RenderFrameIdentical
        || ((OptMask & ComputeOpt_SwapSkip) && gpu.GPU3D.RenderSceneRepeated);
    // New targets are empty and a frame after a paced skip is never the same; a redraw leaves the texture cache alone.
    bool redraw = PaceRedraw && PaceStale;
    // Internal resolution 1x has no extra pixels to show upscaled texels with.
    if (!redraw && Texcache.SetUpscale(ScaleFactor > 1 ? std::clamp(gpu.TexUpscale, 0, (int)TexUpscale_xBRZOutlines) : TexUpscale_Off))
    {
        TexcacheEmptied = true;
        ForceRender = true;
    }
    // before this render takes any layers, and forced, as a scene that stands still isn't drawn again
    if (!redraw && Texcache.DropSettled(gpu.NDS.NumFrames))
        ForceRender = true;
    bool texInvalidated = false;
    bool vramDirty = !redraw && Texcache.Update(gpu, clrBitmapDirty, texInvalidated);
    SLOW_LAP(Texcache);
    // TexSkip: a VRAM write counts only if cached textures or the clear bitmap could change the output.
    bool clearBitmapChanged = (gpu.GPU3D.RenderDispCnt & (1<<14)) && (ClearBitmapDirty | clrBitmapDirty) != 0;
    bool texChanged = vramDirty;
    if (OptMask & ComputeOpt_TexSkip)
        texChanged = vramDirty && (texInvalidated || TexcacheEmptied || clearBitmapChanged);

    // debug only: what keeps this frame from being left out as identical, a bit per Why_ cause
    u32 why = 0;
    if (gpu.ComputeWhy)
    {
        LogWhy(gpu);
        if (gpu.VCount == 215 && !PaceRedraw)
            WhyLog.Frames++;
        else
            WhyLog.Extra++;

        u8 change = gpu.GPU3D.RenderFrameChange;
        if (!identical)
        {
            if (change & GPU3D::FrameChange_Flush) why |= 1 << Why_Flush;
            if (change & GPU3D::FrameChange_Regs) why |= 1 << Why_Regs;
            if (change & GPU3D::FrameChange_HalfCam) why |= 1 << Why_HalfCam;
            // HalfCamera outside VBlank, or the latched state was replaced (state load, reset, engine off).
            if (change == 0) why |= 1 << Why_Other;
        }
        if (texChanged)
        {
            if (texInvalidated || TexcacheEmptied) why |= 1 << Why_TexInval;
            else if (clearBitmapChanged) why |= 1 << Why_ClearBitmap;
            else why |= 1 << Why_TexDirty;
        }
        if (ForceRender) why |= 1 << Why_Force;
        if (PaceStale) why |= 1 << Why_Stale;
    }

    // Identical: the same latched state, textures, settings and targets, so a render writes the same pixels.
    if (!redraw && !texChanged && identical && !ForceRender && !PaceStale)
    {
        // With TexSkip the clear bitmap VRAM can be written while the mode is off; its bits wait for the mode.
        ClearBitmapDirty |= clrBitmapDirty;
        if (gpu.ComputeWhy)
        {
            WhyLog.Same++;
            WhyLog.TexSaved += vramDirty;
            WhyLog.SwapSaved += !gpu.GPU3D.RenderFrameIdentical;
        }
#ifdef MELONADE_DEBUG_TOOLS
        if (Stats)
            Stats->Sec.Skipped++;
#endif
        if (gpu.VCount == 215)
            Cadence.NoteIdentical();
        return false;
    }

    // Adaptive3D: a changed or left-out-scene frame is drawn when the cadence says so; divisor 1 always draws.
    bool adaptiveAsked = gpu.VCount == 215 && !PaceRedraw;
    if (adaptiveAsked)
    {
        int divisor = std::clamp(gpu.Adaptive3D, 1, AdaptiveCadence::MaxDivisor);
        bool changed = texChanged || !identical || ForceRender;
        bool canSkip = divisor > 1 && CanSkipForPace(gpu, keep, captured);
        u32 refusedBefore = gpu.Adaptive3DCount.Refused;
        bool draw = Cadence.Decide(divisor, changed, PaceStale, canSkip, gpu.Adaptive3DCount);
        if (gpu.Adaptive3DCount.Refused != refusedBefore)
            gpu.Adaptive3DCount.CountWhy(AdaptiveSkipWhy(gpu, keep, captured));
        if (!draw)
        {
            ClearBitmapDirty |= clrBitmapDirty;
            PaceStale = true;
            return false;
        }
    }

    if (gpu.ComputePace != 0 && PaceFences.Count >= 2)
    {
        if (gpu.ComputePace == 2 && CanSkipForPace(gpu, keep, captured))
        {
            // Left out like an identical frame, but the scene changed, so keep the clear bitmap bits for the next render.
            ClearBitmapDirty |= clrBitmapDirty;
            PaceStale = true;
            PaceLog.Skipped++;
            WhyLog.Paced += gpu.ComputeWhy;
            // the cadence's scenes since its last draw stand, as this one wasn't drawn either
            if (adaptiveAsked)
                Cadence.UndoDraw(gpu.Adaptive3DCount);
            return false;
        }

        // it has to be drawn, so the queue is kept short by waiting
        if (gpu.ComputePace == 2)
            PaceLog.Kept++;
        WaitForPace();
    }
    SLOW_LAP(Pace);

    if (gpu.ComputeWhy)
    {
        WhyLog.Renders++;
        WhyLog.Captured += captured;
        WhyLog.FlushSame += (why & (1 << Why_Flush)) && (gpu.GPU3D.RenderFrameChange & GPU3D::FrameChange_FlushSame);
        for (int i = 0; i < Why_Count; i++)
        {
            WhyLog.Cause[i] += (why >> i) & 1;
            WhyLog.Sole[i] += why == (1u << i);
        }
    }

    if (redraw)
        PaceLog.Redraws++;
    PaceStale = false;
    ForceRender = false;
    TexcacheEmptied = false;
    return true;
}

// The clear bitmap's color and depth textures, from VRAM slots 2 and 3, for the slots written since their last upload.
void ComputeRenderer::UploadClearBitmap(GPU& gpu, u8 clrBitmapDirty)
{
    // if we're using a clear bitmap, set that up
    ClearBitmapDirty |= clrBitmapDirty;
    if (gpu.GPU3D.RenderDispCnt & (1<<14))
    {
        if (ClearBitmapDirty & (1<<0))
        {
            u16* vram = (u16*)&gpu.VRAMFlat_Texture[0x40000];
            for (int i = 0; i < 256*256; i++)
            {
                u16 color = vram[i];
                u32 a = (color & 0x8000) ? 31 : 0;

                ClearBitmap[0][i] = Color6(color) | (a << 24);
            }

            glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[0]);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, ClearBitmap[0]);
        }

        if (ClearBitmapDirty & (1<<1))
        {
            u16* vram = (u16*)&gpu.VRAMFlat_Texture[0x60000];
            for (int i = 0; i < 256*256; i++)
            {
                u16 val = vram[i];
                u32 depth = ((val & 0x7FFF) * 0x200) + 0x1FF;
                u32 fog = (val & 0x8000) << 9;

                ClearBitmap[1][i] = depth | fog;
            }

            glBindTexture(GL_TEXTURE_2D, ClearBitmapTex[1]);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 256, 256, GL_RED_INTEGER, GL_UNSIGNED_INT, ClearBitmap[1]);
        }

        ClearBitmapDirty = 0;
    }
    SLOW_LAP(ClearBitmap);
}

// The variants and the y-span setup of the polygons that fit, with their tile bounds, for the GPU's passes and SporkGL's hulls.
void ComputeRenderer::SetupPolygons(GPU& gpu, PolygonSetup& setup)
{
    int& numYSpans = setup.NumYSpans;
    int& numSetupIndices = setup.NumSetupIndices;
    // Only polygons that fit the span buffers are kept; WideMelon's wide list can exceed MaxPolygons.
    int& numPolygons = setup.NumPolygons;
    numPolygons = std::min((int)gpu.GPU3D.RenderNumPolygons, MaxPolygons);
    const int maxSetupIndices = (int)YSpanIndices.size();

    u32& numVariants = setup.NumVariants;
    u32 prevVariant, prevTexLayer;
    Variant* variants = setup.Variants;
    u32* variantTileBound = setup.VariantTileBound;
    u32& totalTileBound = setup.TotalTileBound;

    bool enableTextureMaps = gpu.GPU3D.RenderDispCnt & (1<<0);
    // the positions SporkGL's hulls are made from, after the loop, while it could draw this render
    const bool sporkPositions = SporkWanted != 0 && SporkReady;

    for (int i = 0; i < numPolygons; i++)
    {
        Polygon* polygon = gpu.GPU3D.RenderPolygonRAM[i];

        u32 nverts = polygon->NumVertices;
        u32 vtop = polygon->VTop, vbot = polygon->VBottom;

        u32 curVL = vtop, curVR = vtop;
        u32 nextVL, nextVR;

        RenderPolygons[i].FirstXSpan = numSetupIndices;
        RenderPolygons[i].Attr = polygon->Attr;

        /*
            Some games really like to spam small textures, often
            to store the data like PPU tiles. E.g. Shantae
            or some Mega Man game. Fortunately they are usually kind
            enough to not vary the texture size all too often (usually
            they just use 8x8 or 16x for everything).

            This is the reason we have this whole mess where textures of
            the same size are put into array textures. This allows
            to increase the batch size.
            Less variance between each Variant hah!
        */
        bool foundVariant = false;
        if (i > 0)
        {
            // if the whole texture attribute matches
            // the texture layer will also match
            Polygon* prevPolygon = gpu.GPU3D.RenderPolygonRAM[i - 1];
            foundVariant = prevPolygon->TexParam == polygon->TexParam
                && prevPolygon->TexPalette == polygon->TexPalette
                && (prevPolygon->Attr & 0x30) == (polygon->Attr & 0x30)
                && prevPolygon->IsShadowMask == polygon->IsShadowMask;
        }

        if (!foundVariant)
        {
            Variant variant;
            variant.BlendMode = polygon->IsShadowMask ? 4 : ((polygon->Attr >> 4) & 0x3);
            variant.Texture = 0;
            variant.Sampler = 0;
            u32* textureLastVariant = nullptr;
            // we always need to look up the texture to get the layer of the array texture
            if (enableTextureMaps && (polygon->TexParam >> 26) & 0x7)
            {
#ifdef MELONADE_DEBUG_TOOLS
                // a texture the cache doesn't have yet is decoded and uploaded here
                s64 texStart = SteadyNowNs();
#endif
                Texcache.GetTexture(gpu, polygon->TexParam, polygon->TexPalette, variant.Texture, prevTexLayer, textureLastVariant);
#ifdef MELONADE_DEBUG_TOOLS
                Slow.TexGet += SteadyNowNs() - texStart;
#endif
                bool wrapS = (polygon->TexParam >> 16) & 1;
                bool wrapT = (polygon->TexParam >> 17) & 1;
                bool mirrorS = (polygon->TexParam >> 18) & 1;
                bool mirrorT = (polygon->TexParam >> 19) & 1;
                variant.Sampler = Samplers[(wrapS ? (mirrorS ? 2 : 1) : 0) + (wrapT ? (mirrorT ? 2 : 1) : 0) * 3];

                if (*textureLastVariant < numVariants && variants[*textureLastVariant] == variant)
                {
                    foundVariant = true;
                    prevVariant = *textureLastVariant;
                }
            }

            if (!foundVariant)
            {
                for (int j = numVariants - 1; j >= 0; j--)
                {
                    if (variants[j] == variant)
                    {
                        foundVariant = true;
                        prevVariant = j;
                        break;
                    }
                }

                if (!foundVariant)
                {
                    if (numVariants == MaxVariants)
                    {
                        // out of variants, drop this polygon and the rest of the frame
                        numPolygons = i;
                        break;
                    }
                    prevVariant = numVariants;
                    variantTileBound[numVariants] = 0;
                    variants[numVariants] = variant;
                    variants[numVariants].Width = TextureWidth(polygon->TexParam);
                    variants[numVariants].Height = TextureHeight(polygon->TexParam);
                    numVariants++;
                }

                if (textureLastVariant)
                    *textureLastVariant = prevVariant;
            }
        }
        RenderPolygons[i].Variant = prevVariant;
        RenderPolygons[i].TextureLayer = (float)prevTexLayer;

        if (polygon->FacingView)
        {
            nextVL = curVL + 1;
            if (nextVL >= nverts) nextVL = 0;
            nextVR = curVR - 1;
            if ((s32)nextVR < 0) nextVR = nverts - 1;
        }
        else
        {
            nextVL = curVL - 1;
            if ((s32)nextVL < 0) nextVL = nverts - 1;
            nextVR = curVR + 1;
            if (nextVR >= nverts) nextVR = 0;
        }

        s32 scaledPositions[10][2];
        s32 ytop = ScreenHeight, ybot = 0;
        for (int i = 0; i < polygon->NumVertices; i++)
        {
            if (HiresCoordinates)
            {
                scaledPositions[i][0] = (polygon->Vertices[i]->HiresPosition[0] * ScaleFactor) >> 4;
                scaledPositions[i][1] = (polygon->Vertices[i]->HiresPosition[1] * ScaleFactor) >> 4;
            }
            else
            {
                scaledPositions[i][0] = polygon->Vertices[i]->FinalPosition[0] * ScaleFactor;
                scaledPositions[i][1] = polygon->Vertices[i]->FinalPosition[1] * ScaleFactor;
            }
            if (WideFrame)
                scaledPositions[i][0] = WideVertexX(polygon->Vertices[i]->HiresPosition[0]);
            if (WideFrameY)
                scaledPositions[i][1] = WideVertexY(polygon->Vertices[i]->HiresPosition[1]);
            ytop = std::min(scaledPositions[i][1], ytop);
            ybot = std::max(scaledPositions[i][1], ybot);
        }

        // The span buffers are sized by guesses: one y-span per vertex side and one setup index per line.
        if (numYSpans + 2 * (int)nverts > YSpanSetupLimit
            || numSetupIndices + std::max(ybot - ytop, 1) > maxSetupIndices)
        {
            numPolygons = i;
            break;
        }

        RenderPolygons[i].YTop = ytop;
        RenderPolygons[i].YBot = ybot;
        RenderPolygons[i].XMin = ScreenWidth;
        RenderPolygons[i].XMax = 0;

        if (ybot == ytop)
        {
            vtop = 0; vbot = 0;

            RenderPolygons[i].YBot++;

            int j = 1;
            if (scaledPositions[j][0] < scaledPositions[vtop][0]) vtop = j;
            if (scaledPositions[j][0] > scaledPositions[vbot][0]) vbot = j;

            j = nverts - 1;
            if (scaledPositions[j][0] < scaledPositions[vtop][0]) vtop = j;
            if (scaledPositions[j][0] > scaledPositions[vbot][0]) vbot = j;

            assert(numYSpans < MaxYSpanSetups);
            u32 curSpanL = numYSpans;
            SetupYSpanDummy(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, vtop, 0, scaledPositions);
            assert(numYSpans < MaxYSpanSetups);
            u32 curSpanR = numYSpans;
            SetupYSpanDummy(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, vbot, 1, scaledPositions);

            YSpanIndices[numSetupIndices].PolyIdx = i;
            YSpanIndices[numSetupIndices].SpanIdxL = curSpanL;
            YSpanIndices[numSetupIndices].SpanIdxR = curSpanR;
            YSpanIndices[numSetupIndices].Y = ytop;
            numSetupIndices++;
        }
        else
        {
            u32 curSpanL = numYSpans;
            assert(numYSpans < MaxYSpanSetups);
            SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVL, nextVL, 0, scaledPositions);
            u32 curSpanR = numYSpans;
            assert(numYSpans < MaxYSpanSetups);
            SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVR, nextVR, 1, scaledPositions);

            for (u32 y = ytop; y < ybot; y++)
            {
                if (y >= scaledPositions[nextVL][1] && curVL != polygon->VBottom)
                {
                    while (y >= scaledPositions[nextVL][1] && curVL != polygon->VBottom)
                    {
                        curVL = nextVL;
                        if (polygon->FacingView)
                        {
                            nextVL = curVL + 1;
                            if (nextVL >= nverts)
                                nextVL = 0;
                        }
                        else
                        {
                            nextVL = curVL - 1;
                            if ((s32)nextVL < 0)
                                nextVL = nverts - 1;
                        }
                    }


                    assert(numYSpans < MaxYSpanSetups);
                    curSpanL = numYSpans;
                    SetupYSpan(&RenderPolygons[i], &YSpanSetups[numYSpans++], polygon, curVL, nextVL, 0, scaledPositions);
                }
                if (y >= scaledPositions[nextVR][1] && curVR != polygon->VBottom)
                {
                    while (y >= scaledPositions[nextVR][1] && curVR != polygon->VBottom)
                    {
                        curVR = nextVR;
                        if (polygon->FacingView)
                        {
                            nextVR = curVR - 1;
                            if ((s32)nextVR < 0)
                                nextVR = nverts - 1;
                        }
                        else
                        {
                            nextVR = curVR + 1;
                            if (nextVR >= nverts)
                                nextVR = 0;
                        }
                    }

                    assert(numYSpans < MaxYSpanSetups);
                    curSpanR = numYSpans;
                    SetupYSpan(&RenderPolygons[i] ,&YSpanSetups[numYSpans++], polygon, curVR, nextVR, 1, scaledPositions);
                }

                YSpanIndices[numSetupIndices].PolyIdx = i;
                YSpanIndices[numSetupIndices].SpanIdxL = curSpanL;
                YSpanIndices[numSetupIndices].SpanIdxR = curSpanR;
                YSpanIndices[numSetupIndices].Y = y;
                numSetupIndices++;
            }
        }

        {
            // Tiles the bounding box touches, a pixel wider each side for edge rounding; bottom Y is exclusive.
            const RenderPolygon& rp = RenderPolygons[i];
            s32 tileX0 = std::max(rp.XMin - 1, 0) / TileSize;
            s32 tileX1 = std::min(rp.XMax + 1, ScreenWidth - 1) / TileSize;
            s32 tileY0 = std::max(rp.YTop, 0) / TileSize;
            s32 tileY1 = (std::min(rp.YBot, ScreenHeight) - 1) / TileSize;
            if (tileX1 >= tileX0 && tileY1 >= tileY0 && rp.YBot > 0)
            {
                u32 tiles = (u32)((tileX1 - tileX0 + 1) * (tileY1 - tileY0 + 1));
                variantTileBound[prevVariant] += tiles;
                totalTileBound += tiles;
            }
        }
        if (sporkPositions)
            memcpy(SporkPositions[i], scaledPositions, nverts * sizeof(scaledPositions[0]));

        //printf("polygon min max %d %d | %d %d\n", RenderPolygons[i].XMin, RenderPolygons[i].XMinY, RenderPolygons[i].XMax, RenderPolygons[i].XMaxY);
    }
}

// Storage and room in Compute's work buffers for this render; false when they are missing or too small, and it is not drawn.
bool ComputeRenderer::EnsureWorkBuffers(const GPU& gpu, const PolygonSetup& setup, bool computePasses, bool fused)
{
    const int numYSpans = setup.NumYSpans;
    const int numSetupIndices = setup.NumSetupIndices;
    const int maxSetupIndices = (int)YSpanIndices.size();
    const u32 totalTileBound = setup.TotalTileBound;
    // Fused renders use Compute's work buffers too (final tile memory, bins), so SporkGL's empty ones are allocated for them.
    const bool needsWork = computePasses || fused;
    // Give Compute's work buffers storage if SporkGL left them empty, unless retries are paused (AllocRetryIn).
    if (needsWork && !ComputeWorkAlloc)
    {
        if (AllocRetryIn > 0)
            AllocRetryIn--;
        else
        {
            s64 start = SteadyNowNs();
            AllocComputeWork();
            double allocMs = (SteadyNowNs() - start) / 1e6;
            if (SporkWanted != 0)
            {
                SporkLog.Allocs++;
                SporkLog.AllocMs += allocMs;
            }
#ifdef MELONADE_DEBUG_TOOLS
            LogSporkMemory("alloc", allocMs);
#endif
            SLOW_LAP(Grow);
        }
    }
    // the frame isn't drawn then (below), so nothing grows for it
    const bool workMissing = needsWork && !ComputeWorkAlloc;
    // SporkGL's draws only use the X spans of what grows
    const u32 tileBound = computePasses ? totalTileBound : 0;
    if (numYSpans > 0 && !workMissing)
    {
        // Make room in the tile memory and X spans for this frame; with ComputeGrow off take the most at first use.
        if (gpu.ComputeGrow)
            GrowWorkBuffers(tileBound, (u32)numSetupIndices);
        else
            GrowWorkBuffers(computePasses ? (u32)MaxWorkTiles : 0, (u32)maxSetupIndices);
        SLOW_LAP(Grow);
    }

    return !(workMissing
        || (numYSpans > 0 && (std::min(tileBound, (u32)MaxWorkTiles) > (u32)WorkTileRoom || numSetupIndices > XSpanRoom)));
}

// The y-spans, setup indices and polygons to their buffers, and the storage buffers bound to the passes' slots.
void ComputeRenderer::UploadRenderInputs(int numPolygons, int numYSpans, int numSetupIndices)
{
    if (numYSpans > 0)
    {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, YSpanSetupMemory);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, sizeof(SpanSetupY)*numYSpans, YSpanSetups);

        glBindBuffer(GL_TEXTURE_BUFFER, YSpanIndicesTextureMemory);
        glBufferSubData(GL_TEXTURE_BUFFER, 0, numSetupIndices*4*2, YSpanIndices.data());

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, RenderPolygonMemory);
        // new storage, else Adreno lets this overwrite what the last render's SporkGL draws still read (code-notes.md)
        if (SporkReady)
            glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(RenderPolygon)*RenderPolygonCapacity, nullptr, GL_DYNAMIC_DRAW);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, numPolygons*sizeof(RenderPolygon), RenderPolygons);
        if (SporkReady)
        {
            glBindTexture(GL_TEXTURE_BUFFER, SporkPolygonTex);
            glTexBuffer(GL_TEXTURE_BUFFER, GL_R32UI, RenderPolygonMemory);
            glBindTexture(GL_TEXTURE_BUFFER, 0);
        }
        // we haven't accessed image data yet, so we don't need to invalidate anything
    }

    //printf("found via %d %d %d of %d\n", foundviatexcache, foundviaprev, numslow, RenderNumPolygons);

    // bind everything
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, RenderPolygonMemory);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, XSpanSetupMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 2, YSpanSetupMemory);

    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 5, FinalTileMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 6, BinResultMemory);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 7, WorkDescMemory);
}

// The render's uniform block: counts, DISP3DCNT, alpha test, clear, toon, fog and edge values, the colors as the programs read them.
void ComputeRenderer::FillMetaUniform(const GPU& gpu, int numPolygons, u32 numVariants, MetaUniform& meta) const
{
    meta.DispCnt = gpu.GPU3D.RenderDispCnt;
    meta.NumPolygons = numPolygons;
    meta.NumVariants = numVariants;
    meta.AlphaRef = gpu.GPU3D.RenderAlphaRef;
    {
        u32 a = (gpu.GPU3D.RenderClearAttr1 >> 16) & 0x1F;
        meta.ClearColor = Color6(gpu.GPU3D.RenderClearAttr1) | (a << 24);
        meta.ClearDepth = ((gpu.GPU3D.RenderClearAttr2 & 0x7FFF) * 0x200) + 0x1FF;
        meta.ClearAttr = gpu.GPU3D.RenderClearAttr1 & 0x3F008000;

        // Native pixels wrapping at 256 across the target, x=0 at DS column 0 of a wide one.
        meta.ClearBitmapOffset[0] = ((int)((gpu.GPU3D.RenderClearAttr2 >> 16) & 0xFF) - TargetLeft()) & 0xFF;
        meta.ClearBitmapOffset[1] = ((int)((gpu.GPU3D.RenderClearAttr2 >> 24) & 0xFF) - TargetTop()) & 0xFF;
    }
    const s32 wideSize[4] = {ScreenWidth, ScreenHeight, MaxWorkTiles, 0};
    const s32 wideOutput[4] = {TargetWidth * ScaleFactor, OutputHeight, TargetLeft(), TargetTop()};
    std::copy(std::begin(wideSize), std::end(wideSize), meta.WideSize);
    std::copy(std::begin(wideOutput), std::end(wideOutput), meta.WideOutput);
    for (u32 i = 0; i < 32; i++)
    {
        meta.ToonTable[i*4+0] = Color6(gpu.GPU3D.RenderToonTable[i]);
    }
    for (u32 i = 0; i < 34; i++)
    {
        meta.ToonTable[i*4+1] = gpu.GPU3D.RenderFogDensityTable[i];
    }
    for (u32 i = 0; i < 8; i++)
    {
        meta.ToonTable[i*4+2] = Color6(gpu.GPU3D.RenderEdgeTable[i]);
    }
    meta.FogOffset = gpu.GPU3D.RenderFogOffset;
    meta.FogShift = gpu.GPU3D.RenderFogShift;
    {
        u32 fogA = (gpu.GPU3D.RenderFogColor >> 16) & 0x1F;
        meta.FogColor = Color6(gpu.GPU3D.RenderFogColor) | (fogA << 24);
    }
}

void ComputeRenderer::RenderFrame(GPU& gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    RenderFrameStartNs = SteadyNowNs();
    Slow = {};
    SlowLast = RenderFrameStartNs;
    SlowFirsts = 0;
    // the SPORK line's pace wait, for a render SporkGL draws
    s64 paceWaitNs = 0;
    // a render that returns early draws nothing, so GetLine's capture wait isn't SporkGL's
    SporkLastDrawn = false;
    if (gpu.ComputeTimers || gpu.ComputePeaks || gpu.ComputeSync || Stats)
        UpdateStats(gpu);
    Hash3DFullOn = gpu.Hash3DFullLogging;
    Readback.Log.Frame(gpu.CaptureReadTiming, "compute", Readback.UsesHardware());
#endif
    CaptureSpinUs = ResolveCaptureSpinUs(gpu.CaptureSpinUs);
    // the COMPWHY log tells a swap with the same scene from one with a new scene
    gpu.GPU3D.SceneHashLogging = gpu.ComputeWhy;

    // GPU::ComputePace: leaves a fence for each earlier render the GPU hasn't finished
    if (gpu.ComputePace != 0 || PaceFences.Count != 0)
        UpdatePace(gpu);
    // An earlier unfinished render means the GPU is behind; counted once per frame, not for redraws.
    if (gpu.VCount == 215 && !PaceRedraw)
        gpu.Adaptive3DCount.Late += PaceFences.Count >= 1;
    SLOW_LAP(Pace);
    // whether line 0 of this frame read the 3D back, for CanSkipForPace
    bool captured = CapturedSinceRender;
    if (gpu.VCount == 215)
        CapturedSinceRender = false;

    bool keep = KeepRequested;
    KeepRequested = false;
    // an earlier readback is of the frame this replaces (a skipped one too, to keep it simple)
    DropEarlyCapture();

    ReadSwitchesAndResize(gpu, keep);
#ifdef MELONADE_DEBUG_TOOLS
    // after the compile above, which builds DepthBlend with the counters too while they're on
    if (gpu.ComputeDepthStats || DepthStatsOn || DepthCounter)
        UpdateDepthStats(gpu);
#endif
    // Runs after setup and compile, before anything else this frame, which is the game's first frame.
    if (WarmPending)
    {
        WarmPending = false;
        if (WarmEnabled)
            Warm();
    }
    SLOW_LAP(Warm);

    // A missing program (COMPFAIL) draws nothing, and both images are cleared once since neither has this config's frame.
    if (MissingPrograms != 0)
    {
        if (!MissingLogged)
        {
            MissingLogged = true;
            ClearImages();
            Platform::Log(Platform::LogLevel::Error, "COMPFAIL %d of Compute's programs didn't build, the 3D isn't drawn\n", MissingPrograms);
        }
        // The blank image has nothing stale to redraw, and the first render after the programs return must draw.
        PaceStale = false;
        ForceRender = true;
        return;
    }

    WideFrame = TargetWidth != WideMelon::NativeWidth || gpu.GPU3D.RenderViewWidth != WideMelon::NativeWidth;
    // the target's columns left of DS column 0 less the polygons' (and rows above line 0), in hi-res pixels
    WideXAdjust = (TargetLeft() - ((gpu.GPU3D.RenderViewWidth - WideMelon::NativeWidth) / 2 + gpu.GPU3D.RenderViewShiftX)) * 16;
    WideFrameY = TargetMargin != 0 || gpu.GPU3D.RenderViewMargin != 0;
    WideYAdjust = (TargetTop() - (gpu.GPU3D.RenderViewMargin + gpu.GPU3D.RenderViewShiftY)) * 16;

    assert(!NeedsShaderCompile());
    u8 clrBitmapDirty = 0;
#ifdef MELONADE_DEBUG_TOOLS
    const s64 waitedBefore = PaceLog.WaitNs;
#endif
    if (!DecideRender(gpu, keep, captured, clrBitmapDirty))
        return;
#ifdef MELONADE_DEBUG_TOOLS
    // the pace wait in DecideRender, the only change to WaitNs since UpdatePace
    paceWaitNs = PaceLog.WaitNs - waitedBefore;
#endif

    // the final pass writes every texel of the image, so the spare one needs nothing else
    if (keep)
        KeepFramebuffer();

    UploadClearBitmap(gpu, clrBitmapDirty);

    PolygonSetup setup;
    SetupPolygons(gpu, setup);
    const int numPolygons = setup.NumPolygons;
    const int numYSpans = setup.NumYSpans;
    const int numSetupIndices = setup.NumSetupIndices;
    const u32 numVariants = setup.NumVariants;
    const Variant* variants = setup.Variants;
    const u32* variantTileBound = setup.VariantTileBound;
    const u32 totalTileBound = setup.TotalTileBound;

#ifdef MELONADE_DEBUG_TOOLS
    // before this render is counted, so each line has whole renders
    if (SporkWanted != 0)
    {
        if (SporkMemPending)
        {
            SporkMemPending = false;
            LogSporkMemory("targets", -1);
        }
        LogSpork();
    }
#endif
    // whether SporkGL draws this render, else why not (counted for the SPORK line)
    const bool spork = SporkWanted != 0 && SporkFallback(gpu, totalTileBound) == SporkWhy_Draw;
    // computefuse: FusedTile draws this render (mode 1) or runs after Compute's passes to compare (mode 2), else why not
    const int fuseMode = FuseMode();
    if (fuseMode != 0)
        LogFuse();
    const int fuseWhy = fuseMode != 0 ? FuseFallback(gpu, totalTileBound, numPolygons, numYSpans, numVariants, variants)
        : FuseWhy_Count;
    const bool fused = fuseMode == 1 && fuseWhy == FuseWhy_Draw;
    const bool fuseCheck = fuseMode == 2 && fuseWhy == FuseWhy_Draw;
#ifdef MELONADE_DEBUG_TOOLS
    // SPORK line times before the hulls and of the hulls, counted once the render is sure to be drawn.
    s64 setupNs = 0, hullNs = 0;
#endif
    if (spork)
    {
        // its hulls, in a loop of their own so the SPORK line times it with two clock reads
#ifdef MELONADE_DEBUG_TOOLS
        const s64 hullStart = SteadyNowNs();
        setupNs = hullStart - RenderFrameStartNs - paceWaitNs;
#endif
        SporkVertexCount = SporkIndexCount = 0;
        for (int i = 0; i < numPolygons; i++)
            SetSporkGeometry(i, *gpu.GPU3D.RenderPolygonRAM[i]);
        SporkFirstIndex[numPolygons] = SporkIndexCount;
        SporkFirstVertex[numPolygons] = SporkVertexCount;
#ifdef MELONADE_DEBUG_TOOLS
        hullNs = SteadyNowNs() - hullStart;
#endif
    }
    SLOW_LAP(Setup);
    // Compute's passes draw this render: all in Compute mode, as a fallback in SporkGL, or both in check mode.
    const bool computePasses = (!spork || SporkWanted == 2) && !fused;
    // After a failed grow the frame is not drawn and the image stays as the last render left it.
    if (!EnsureWorkBuffers(gpu, setup, computePasses, fused))
    {
        if (keep)
        {
            SpareFramebuffer = Framebuffer;
            Framebuffer = KeptFramebuffer;
            KeptFramebuffer = 0;
        }
        ForceRender = true;
        // Not counted as SporkGL's in the SPORK line (check mode, or an X span room too small).
        if (spork)
            SporkLog.Renders[SporkWhy_Draw]--;
        if (fuseWhy == FuseWhy_Draw)
        {
            FuseLog.Renders[FuseWhy_Draw]--;
            FuseLog.Chunks -= (u64)FuseChunks;
            if (totalTileBound > (u32)MaxWorkTiles)
                FuseLog.Overbound--;
        }
#ifdef MELONADE_DEBUG_TOOLS
        LogSlow(numPolygons, numVariants, totalTileBound, numSetupIndices);
#endif
        return;
    }
#ifdef MELONADE_DEBUG_TOOLS
    if (spork)
    {
        SporkLog.SetupNs += setupNs;
        SporkLog.HullNs += hullNs;
        SporkLog.PaceNs += paceWaitNs;
    }
    SporkLastDrawn = spork;
#endif

    UploadRenderInputs(numPolygons, numYSpans, numSetupIndices);

    MetaUniform meta;
    FillMetaUniform(gpu, numPolygons, numVariants, meta);

    glBindBuffer(GL_UNIFORM_BUFFER, MetaUniformMemory);
    glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof(MetaUniform), &meta);
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, MetaUniformMemory);
    SLOW_LAP(Upload);

#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
    {
        Stats->NoteFrame((u32)numPolygons, numVariants, numYSpans > 0 ? numVariants : 0, (u32)numSetupIndices, (u32)numYSpans, totalTileBound,
            numPolygons < (int)gpu.GPU3D.RenderNumPolygons);
        Stats->BeginSet(false);
    }
#endif

    // SporkGL draws the render, else Compute's passes do; check mode (2) compares SporkGL's targets with DepthBlend's.
    if (spork && SporkWanted != 2)
        Greg::RunFrame(*this, gpu, numPolygons, numSetupIndices, numYSpans, variants, meta);
    else if (fused)
    {
        DrawFused(gpu, numPolygons, numSetupIndices, numYSpans);
        RunFinalPass(gpu, false);
    }
    else
    {
        bool wbuffer = DrawCompute(gpu, numPolygons, numVariants, numSetupIndices, numYSpans, variants, variantTileBound,
            totalTileBound);
        if (spork)
        {
            if (numYSpans > 0)
                RunSporkRowBin(numSetupIndices);
            DrawSpork(numPolygons, variants, wbuffer, meta);
            // numbered like HASH3DF (GPU3D::VCount215)
            CheckSpork(meta.DispCnt, gpu.GetHashFrame() + 1);
        }
        if (fuseCheck)
            CheckFused(gpu, numPolygons, numYSpans, wbuffer);
        RunFinalPass(gpu, false);
    }

#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
    {
        Stats->EndSet();
        if (Stats->WantPeaks)
        {
            // VariantWorkCount[0].w is known only to the GPU, so mapping it waits; without polygons it is stale.
            u32 wanted = 0;
            if (numYSpans > 0 && computePasses)
            {
                glBindBuffer(GL_COPY_READ_BUFFER, BinResultMemory);
                const u32* counts = (const u32*)glMapBufferRange(GL_COPY_READ_BUFFER,
                    offsetof(BinResultHeader, VariantWorkCount), 4 * sizeof(u32), GL_MAP_READ_BIT);
                if (counts)
                {
                    wanted = counts[3];
                    glUnmapBuffer(GL_COPY_READ_BUFFER);
                }
                glBindBuffer(GL_COPY_READ_BUFFER, 0);
            }
            Stats->NoteWorkTiles(wanted, (u32)MaxWorkTiles, (u32)WorkTileRoom, totalTileBound);
        }
    }
#endif

    // ComputePace fence, flushed at once because the frontend's frame-end flush does not run while the DS sleeps.
    if (gpu.ComputePace != 0)
    {
        PaceFences.Push();
        glFlush();
        PaceLog.Renders++;
    }
    // for CanSkipForPace, which adaptive 3D asks without pacing too
    PaceRenderNs = SteadyNowNs();

    glBindSampler(0, 0);
#ifdef MELONADE_DEBUG_TOOLS
    SLOW_LAP(End);
    LogSlow(numPolygons, numVariants, totalTileBound, numSetupIndices);
    if (spork)
        SporkLog.RenderNs += SteadyNowNs() - RenderFrameStartNs;
#endif

    // ComputeCheck runs every Nth render with polygons, after all dispatches and COMPSLOW's lap.
    if (gpu.ComputeCheck > 0 && numYSpans > 0 && computePasses)
    {
        if (CheckRenders++ % (u32)gpu.ComputeCheck == 0)
            RunCheck(numPolygons, numVariants, numSetupIndices, totalTileBound);
    }
}

u32* ComputeRenderer::GetLine(int line)
{
    int stride = 256;

    if (line == 0)
    {
#ifdef MELONADE_DEBUG_TOOLS
        s64 start = SteadyNowNs();
#endif
        Readback.Read(Readback.Line0, FramebufferCPU, CaptureSpinUs);
#ifdef MELONADE_DEBUG_TOOLS
        s64 end = SteadyNowNs();
        CaptureMapCount++;
        CaptureSpinNs += Readback.WaitNs;
        CaptureMapWaitNs += end - start - Readback.WaitNs;
        // the SPORK line's capture wait: the poll and the map
        if (SporkLastDrawn)
            SporkLog.CaptureNs += end - start;
        if (RenderFrameStartNs != 0 && end - RenderFrameStartNs < 100000000)
            CaptureSpanNs += end - RenderFrameStartNs;
#endif
    }

    return &FramebufferCPU[stride * line];
}

void ComputeRenderer::SetupAccelFrame()
{
    // the 3D image of the Blit's own frame, kept while the next one is drawn (see KeepFrameForBlit)
    glBindTexture(GL_TEXTURE_2D, KeptFramebuffer ? KeptFramebuffer : Framebuffer);
}

void ComputeRenderer::PrepareCaptureFrame()
{
    ReadBackCaptureFrame(Readback.Line0);
}

void ComputeRenderer::ReadBackCaptureFrame(CaptureReadback::Buffer& buffer) noexcept
{
    glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer.ID);
    glBindFramebuffer(GL_FRAMEBUFFER, CaptureFrameBuffer);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, LowResFramebuffer, 0);
    glReadPixels(0, 0, 256, 192, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, nullptr);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);

    // GetLine(0) polls this before it maps the readback; CaptureSpinUs 0 skips the fence and lets the map sleep.
    Readback.NoteReadback(buffer, CaptureSpinUs > 0);
}

// The target width RenderFrame sizes for; targets shrink only once the game builds geometry at the new width.
int ComputeRenderer::FrameTargetWidth(const GPU& gpu) noexcept
{
    int targetWidth = std::max(ViewWidth, gpu.GPU3D.RenderViewWidth);
    if (!TargetFits(targetWidth, ScaleFactor) ||
        (targetWidth != WideMelon::NativeWidth && !CurGLCompositor.PrepareWide()))
        targetWidth = ViewWidth;
    return targetWidth;
}

// and the margin, as in GLRenderer
int ComputeRenderer::FrameTargetMargin(const GPU& gpu, int targetWidth) const noexcept
{
    if (targetWidth == WideMelon::NativeWidth)
        return 0;
    int viewMargin = gpu.WideY ? WideMelon::SanitizeMargin(ViewMargin, targetWidth) : 0;
    int targetMargin = std::max(viewMargin, gpu.GPU3D.RenderViewMargin);
    if (!MarginFits(targetWidth, targetMargin, ScaleFactor))
        targetMargin = MarginFits(targetWidth, viewMargin, ScaleFactor) ? viewMargin : 0;
    return targetMargin;
}

// A side's columns (or rows) in a target [total] wider than the DS screen: as near [view]'s as the polygons' own on both sides allow.
static int TargetSide(int total, int view, int drawn, int drawnFar) noexcept
{
    return std::max(std::min(view, total - drawnFar), drawn);
}

// The shift RenderFrame draws with: the polygons' own, or in a target bigger than their view one that has all of it.
int ComputeRenderer::FrameTargetShiftX(const GPU& gpu, int targetWidth) const noexcept
{
    const int wing = (targetWidth - WideMelon::NativeWidth) / 2;
    const int drawnWing = (gpu.GPU3D.RenderViewWidth - WideMelon::NativeWidth) / 2;
    const int left = TargetSide(2 * wing, (ViewWidth - WideMelon::NativeWidth) / 2 + ViewShiftX,
        drawnWing + gpu.GPU3D.RenderViewShiftX, drawnWing - gpu.GPU3D.RenderViewShiftX);
    return WideMelon::ClampShift(left - wing, wing);
}

int ComputeRenderer::FrameTargetShiftY(const GPU& gpu, int targetMargin) const noexcept
{
    const int drawnMargin = gpu.GPU3D.RenderViewMargin;
    const int top = TargetSide(2 * targetMargin, ViewMargin + ViewShiftY, drawnMargin + gpu.GPU3D.RenderViewShiftY,
        drawnMargin - gpu.GPU3D.RenderViewShiftY);
    return WideMelon::ClampShift(top - targetMargin, targetMargin);
}

// The compositor's layout follows the targets, so a resizing or shifting render gets the Blit first; else the spare image is kept for it.
bool ComputeRenderer::KeepFrameForBlit(const GPU& gpu)
{
    // as RenderFrame will see it, which TileSizeFor goes by too
    WideList = WantsWideList(gpu);
    int targetWidth = FrameTargetWidth(gpu);
    int targetMargin = FrameTargetMargin(gpu, targetWidth);
    if (targetWidth != TargetWidth || targetMargin != TargetMargin
        || FrameTargetShiftX(gpu, targetWidth) != TargetShiftX || FrameTargetShiftY(gpu, targetMargin) != TargetShiftY
        || TileSizeFor(targetWidth, targetMargin, ScaleFactor, ForcedTileSizeOf(gpu)) != TileSize
        || MaxPolygonsFor(targetWidth, WideList) != MaxPolygons)
        return false;

    KeepRequested = true;
    return true;
}

// This render writes the spare 3D image and the one it replaces is kept for the Blit.
void ComputeRenderer::KeepFramebuffer() noexcept
{
    if (!SpareFramebuffer)
    {
        glGenTextures(1, &SpareFramebuffer);
        glBindTexture(GL_TEXTURE_2D, SpareFramebuffer);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, TargetWidth * ScaleFactor, OutputHeight);
    }

    KeptFramebuffer = Framebuffer;
    Framebuffer = SpareFramebuffer;
    SpareFramebuffer = 0;
}

// BlitAfterReadback: line 0's readback into an early buffer with its own fence, dropped if anything changes the image.
void ComputeRenderer::PrepareEarlyCaptureFrame()
{
    ReadBackCaptureFrame(Readback.Early);
    EarlyCapture = true;
}

// At line 0 with use, the early buffer and fence swap in for GetLine's; otherwise GetLine's stay.
bool ComputeRenderer::TakeEarlyCaptureFrame(bool use)
{
    // this frame reads the 3D back, here or with the PrepareCaptureFrame that follows
    CapturedSinceRender |= use;

    if (!use || !EarlyCapture)
    {
        DropEarlyCapture();
        return false;
    }

    std::swap(Readback.Line0, Readback.Early);
    EarlyCapture = false;
    return true;
}

void ComputeRenderer::DropEarlyCapture() noexcept
{
    EarlyCapture = false;
    CaptureReadback::DropFence(Readback.Early);
}

void ComputeRenderer::FlushCommands()
{
    glFlush();
}

void ComputeRenderer::SetOutputTexture(int buffer, u32 texture)
{
    CurGLCompositor.SetOutputTexture(buffer, (GLuint) texture);
}

void ComputeRenderer::BindOutputTexture(int buffer)
{
    CurGLCompositor.BindOutputTexture(buffer);
}

void ComputeRenderer::Blit(const GPU &gpu)
{
#ifdef MELONADE_DEBUG_TOOLS
    // the compositor's GPU timers, which it starts through BeginGPUTimer
    if (Stats)
        Stats->BeginSet(true);
#endif
    CurGLCompositor.RenderFrame(gpu, *this);
#ifdef MELONADE_DEBUG_TOOLS
    if (Stats)
        Stats->EndSet();
#endif

    // The next final pass writes the kept image after the compositor's reads in command order.
    if (KeptFramebuffer)
    {
        SpareFramebuffer = KeptFramebuffer;
        KeptFramebuffer = 0;
    }
}

void ComputeRenderer::Stop(const GPU &gpu)
{
    CurGLCompositor.Stop(gpu);
    DropEarlyCapture();
    // the renders since the last FUSE line
    if (FuseMode() != 0)
        LogFuse(true);
}

}
