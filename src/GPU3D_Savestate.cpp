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

#include <string.h>
#include <algorithm>
#include <vector>
#include "NDS.h"
#include "GPU.h"
#include "WideMelon.h"
#include "GPU3D_Soft.h"
#include "GPU3D.h"

namespace melonDS
{

void Vertex::DoSavestate(Savestate* file) noexcept
{
    file->VarArray(Position, sizeof(Position));
    file->VarArray(Color, sizeof(Color));
    file->VarArray(TexCoords, sizeof(TexCoords));

    file->Bool32(&Clipped);

    file->VarArray(FinalPosition, sizeof(FinalPosition));
    file->VarArray(FinalColor, sizeof(FinalColor));
    file->VarArray(HiresPosition, sizeof(HiresPosition));
}

// Savestates use upstream's layout; polygons past a bank's native size are written as the bank's first (GP3W has them).
static u32 LogicalIndex(u32 physical, u32 bankSize, u32 nativeSize) noexcept
{
    u32 i = physical % bankSize;
    return (physical / bankSize) * nativeSize + (i < nativeSize ? i : 0);
}

static u32 PhysicalIndex(u32 logical, u32 bankSize, u32 nativeSize) noexcept
{
    return (logical / nativeSize) * bankSize + logical % nativeSize;
}

// a polygon's fields in a savestate, but for its vertex pointers
static void PolygonFieldsSavestate(Polygon* poly, Savestate* file) noexcept
{
    file->Var32(&poly->NumVertices);

    file->VarArray(poly->FinalZ, sizeof(s32)*10);
    file->VarArray(poly->FinalW, sizeof(s32)*10);
    file->Bool32(&poly->WBuffer);

    file->Var32(&poly->Attr);
    file->Var32(&poly->TexParam);
    file->Var32(&poly->TexPalette);

    file->Bool32(&poly->FacingView);
    file->Bool32(&poly->Translucent);

    file->Bool32(&poly->IsShadowMask);
    file->Bool32(&poly->IsShadow);

    if (file->IsAtLeastVersion(4, 1))
        file->Var32((u32*)&poly->Type);
    else
        poly->Type = 0;

    file->Var32(&poly->VTop);
    file->Var32(&poly->VBottom);
    file->Var32((u32*)&poly->YTop);
    file->Var32((u32*)&poly->YBottom);
    file->Var32((u32*)&poly->XTop);
    file->Var32((u32*)&poly->XBottom);

    file->Var32(&poly->SortKey);
}

// after a load, once its vertex pointers are in
static void LoadedPolygonDegenerate(Polygon* poly) noexcept
{
    poly->Degenerate = false;
    poly->PreciseDepth = false;
    poly->Camera = GPU3D::NoSceneCamera;

    for (u32 j = 0; j < poly->NumVertices; j++)
    {
        if (poly->Vertices[j]->Position[3] == 0)
            poly->Degenerate = true;
    }

    if (poly->YBottom > 192) poly->Degenerate = true;
}

void GPU3D::DoSavestate(Savestate* file) noexcept
{
    file->Section("GP3D");

    SoftRenderer* softRenderer = dynamic_cast<SoftRenderer*>(CurrentRenderer.get());
    if (softRenderer && softRenderer->IsThreaded())
    {
        softRenderer->SetupRenderThread(NDS.GPU);
    }

    CmdFIFO.DoSavestate(file);
    CmdPIPE.DoSavestate(file);

    file->Var32(&NumCommands);
    file->Var32(&CurCommand);
    file->Var32(&ParamCount);
    file->Var32(&TotalParams);

    file->Var32(&NumPushPopCommands);
    file->Var32(&NumTestCommands);

    file->Var32(&DispCnt);
    file->Var8(&AlphaRefVal);
    file->Var8(&AlphaRef);

    file->VarArray(ToonTable, 32*2);
    file->VarArray(EdgeTable, 8*2);

    file->Var32(&FogColor);
    file->Var32(&FogOffset);
    file->VarArray(FogDensityTable, 32);

    file->Var32(&ClearAttr1);
    file->Var32(&ClearAttr2);

    file->Var32(&RenderDispCnt);
    file->Var8(&RenderAlphaRef);

    file->VarArray(RenderToonTable, 32*2);
    file->VarArray(RenderEdgeTable, 8*2);

    file->Var32(&RenderFogColor);
    file->Var32(&RenderFogOffset);
    file->Var32(&RenderFogShift);
    file->VarArray(RenderFogDensityTable, 34);

    file->Var32(&RenderClearAttr1);
    file->Var32(&RenderClearAttr2);

    file->Var16(&RenderXPos);

    file->Var32(&ZeroDotWLimit);

    file->Var32(&GXStat);

    file->VarArray(ExecParams, 32*4);
    file->Var32(&ExecParamCount);
    file->Var32((u32*)&CycleCount);
    file->Var64(&Timestamp);

    file->Var32(&MatrixMode);

    file->VarArray(ProjMatrix, 16*4);
    file->VarArray(PosMatrix, 16*4);
    file->VarArray(VecMatrix, 16*4);
    file->VarArray(TexMatrix, 16*4);

    file->VarArray(ProjMatrixStack, 16*4);
    file->VarArray(PosMatrixStack, 32*16*4);
    file->VarArray(VecMatrixStack, 32*16*4);
    file->VarArray(TexMatrixStack, 16*4);

    file->Var32((u32*)&ProjMatrixStackPointer);
    file->Var32((u32*)&PosMatrixStackPointer);
    file->Var32((u32*)&TexMatrixStackPointer);

    file->VarArray(Viewport, sizeof(Viewport));

    file->VarArray(PosTestResult, 4*4);
    file->VarArray(VecTestResult, 2*3);

    file->Var32(&VertexNum);
    file->Var32(&VertexNumInPoly);
    file->Var32(&NumConsecutivePolygons);

    for (Vertex& vtx : TempVertexBuffer)
    {
        vtx.DoSavestate(file);
    }

    if (file->Saving)
    {
        // one past what GP3D's layout holds is none here (GP3W has it)
        u32 index = UINT32_MAX;
        if (LastStripPolygon)
        {
            u32 physical = (u32)(LastStripPolygon - &PolygonRAM[0]);
            if (physical % PolygonRAMSize < NativePolygonRAMSize)
                index = LogicalIndex(physical, PolygonRAMSize, NativePolygonRAMSize);
        }
        file->Var32(&index);
    }
    else
    {
        u32 index = UINT32_MAX;
        file->Var32(&index);
        // checked like GP3W's: a damaged index would point outside PolygonRAM
        if (index != UINT32_MAX && index >= NativePolygonRAMSize * 2)
        {
            file->Error = true;
            index = UINT32_MAX;
        }
        LastStripPolygon = (index == UINT32_MAX) ? nullptr : &PolygonRAM[PhysicalIndex(index, PolygonRAMSize, NativePolygonRAMSize)];
    }

    file->Var32(&CurRAMBank);
    // any other value is bank 1, as everything here reads it; GP3W's checks go by 0 or 1
    if (!file->Saving)
        CurRAMBank = CurRAMBank ? 1 : 0;
    if (file->Saving)
    {
        // The wide list can pass GP3D's capacity, so counts are capped and GP3W has the real ones.
        u32 numVertices = std::min(NumVertices, NativeVertexRAMSize);
        u32 numPolygons = std::min(NumPolygons, NativePolygonRAMSize);
        u32 numOpaquePolygons = NumOpaquePolygons;
        if (numPolygons != NumPolygons)
        {
            numOpaquePolygons = 0;
            for (u32 i = 0; i < numPolygons; i++)
                numOpaquePolygons += !CurPolygonRAM[i].Translucent;
        }
        file->Var32(&numVertices);
        file->Var32(&numPolygons);
        file->Var32(&numOpaquePolygons);
    }
    else
    {
        file->Var32(&NumVertices);
        file->Var32(&NumPolygons);
        file->Var32(&NumOpaquePolygons);
        // NumOpaquePolygons is counted again below, once the polygons are in
        if (NumVertices > NativeVertexRAMSize || NumPolygons > NativePolygonRAMSize)
        {
            file->Error = true;
            NumVertices = 0;
            NumPolygons = 0;
        }
    }

    if (!file->Saving)
    {
        // WideMelon's native view counts, X and Y aren't stored: as if the native view had the same so far
        for (int i = 0; i < 4; i++)
        {
            TempVertexNativeX[i] = TempVertexBuffer[i].Position[0];
            TempVertexNativeY[i] = TempVertexBuffer[i].Position[1];
        }
        NativeNumVertices = NumVertices;
        NativeNumPolygons = NumPolygons;
        // and nothing in the wide list's wing budget, unless GP3W says otherwise
        WingNumVertices = 0;
        WingNumPolygons = 0;
        WideListOverflow = false;
    }

    file->Var32(&FlushRequest);
    file->Var32(&FlushAttributes);

    // in upstream's layout, NativeVertexRAMSize vertices and NativePolygonRAMSize polygons a bank
    for (u32 bank = 0; bank < 2; bank++)
    {
        for (u32 i = 0; i < NativeVertexRAMSize; i++)
            VertexRAM[bank * VertexRAMSize + i].DoSavestate(file);
    }

    for (u32 i = 0; i < NativePolygonRAMSize*2; i++)
    {
        Polygon* poly = &PolygonRAM[PhysicalIndex(i, PolygonRAMSize, NativePolygonRAMSize)];

        // this is a bit ugly, but eh
        // we can't save the pointers as-is, that's a bad idea
        if (file->Saving)
        {
            for (int j = 0; j < 10; j++)
            {
                Vertex* ptr = poly->Vertices[j];
                u32 index = ptr ? LogicalIndex((u32)(ptr - &VertexRAM[0]), VertexRAMSize, NativeVertexRAMSize) : UINT32_MAX;
                file->Var32(&index);
            }
        }
        else
        {
            for (int j = 0; j < 10; j++)
            {
                u32 index = UINT32_MAX;
                file->Var32(&index);
                if (index != UINT32_MAX && index >= NativeVertexRAMSize * 2)
                {
                    file->Error = true;
                    index = UINT32_MAX;
                }
                poly->Vertices[j] = index == UINT32_MAX ? nullptr : &VertexRAM[PhysicalIndex(index, VertexRAMSize, NativeVertexRAMSize)];
            }
        }

        PolygonFieldsSavestate(poly, file);

        if (!file->Saving)
        {
            // LoadedPolygonDegenerate and the renderers read Vertices[j] for every j below NumVertices
            bool valid = poly->NumVertices <= 10;
            for (u32 j = 0; valid && j < poly->NumVertices; j++)
                valid = poly->Vertices[j] != nullptr;
            if (valid)
                LoadedPolygonDegenerate(poly);
            else
            {
                file->Error = true;
                poly->NumVertices = 0;
            }
        }
    }

    if (!file->Saving)
    {
        // and the native view's last strip polygon from the real one, now that the polygon and vertex RAM are in
        NativeStripVerts = LastStripPolygon ? LastStripPolygon->NumVertices : 0;
        NativeStripClipped = 0;
        for (u32 i = 0; i < NativeStripVerts && i < 10; i++)
            NativeStripClipped |= (LastStripPolygon->Vertices[i] && LastStripPolygon->Vertices[i]->Clipped) << i;
    }

    CmdStallQueue.DoSavestate(file);

    file->Var32((u32*)&VertexPipeline);
    file->Var32((u32*)&NormalPipeline);
    file->Var32((u32*)&PolygonPipeline);
    file->Var32((u32*)&VertexSlotCounter);
    file->Var32(&VertexSlotsFree);

    if (!file->Saving)
    {
        ClipMatrixDirty = true;
        UpdateClipMatrix();

        if (VertexIdLog) VertexIdLog->Invalidate();
        // the scene's polygons so far aren't counted, which leaves its pick invalid
        ResetSceneCameras();

        CurVertexRAM = &VertexRAM[CurRAMBank ? VertexRAMSize : 0];
        CurPolygonRAM = &PolygonRAM[CurRAMBank ? PolygonRAMSize : 0];

        // VBlank puts the translucent polygons from NumOpaquePolygons on, so it must be their real count (as GP3W does)
        NumOpaquePolygons = 0;
        for (u32 i = 0; i < NumPolygons; i++)
            NumOpaquePolygons += !CurPolygonRAM[i].Translucent;
    }

    // The state holds the scene itself, never the in-between one; first on a load.
    if (HalfCam && !file->Saving)
        HalfCam->Invalidate();
    const RenderList* renderList = &RenderPolygonRAM;
    u32 renderNumPolygons = RenderNumPolygons;
    if (HalfCam && file->Saving)
        HalfCam->GetRealRenderList(renderList, renderNumPolygons);

    // as GP3D's layout holds it, capped like the counts above
    u32 savedNumPolygons = std::min(renderNumPolygons, NativePolygonRAMSize);
    file->Var32(&savedNumPolygons);
    if (!file->Saving)
    {
        if (savedNumPolygons > NativePolygonRAMSize)
        {
            file->Error = true;
            savedNumPolygons = 0;
        }
        RenderNumPolygons = savedNumPolygons;
        // not in the state. after HalfCam's Invalidate above, which puts the real scene's back
        RenderCamera = {};
        RenderCameras = {};
    }
    if (file->Saving)
    {
        for (u32 i = 0; i < NativePolygonRAMSize; i++)
        {
            const Polygon* p = (*renderList)[i];
            u32 index = p ? LogicalIndex((u32)(p - &PolygonRAM[0]), PolygonRAMSize, NativePolygonRAMSize) : UINT32_MAX;

            file->Var32(&index);
        }
    }
    else
    {
        for (u32 i = 0; i < NativePolygonRAMSize; ++i)
        {
            u32 index = UINT32_MAX;
            file->Var32(&index);
            if (index != UINT32_MAX && index >= NativePolygonRAMSize * 2)
            {
                file->Error = true;
                index = UINT32_MAX;
            }

            RenderPolygonRAM[i] = index == UINT32_MAX ? nullptr : &PolygonRAM[PhysicalIndex(index, PolygonRAMSize, NativePolygonRAMSize)];
        }
        std::fill(RenderPolygonRAM.begin() + NativePolygonRAMSize, RenderPolygonRAM.end(), nullptr);
        // the renderers read every entry below the count, so a render list has no holes there
        for (u32 i = 0; i < RenderNumPolygons; i++)
        {
            if (!RenderPolygonRAM[i])
            {
                file->Error = true;
                RenderNumPolygons = 0;
                break;
            }
        }
    }

    file->VarArray(CurVertex, sizeof(s16)*3);
    file->VarArray(VertexColor, sizeof(u8)*3);
    file->VarArray(TexCoords, sizeof(s16)*2);
    file->VarArray(RawTexCoords, sizeof(s16)*2);
    file->VarArray(Normal, sizeof(s16)*3);

    file->VarArray(LightDirection, sizeof(s16)*4*3);
    file->VarArray(LightColor, sizeof(u8)*4*3);
    file->VarArray(MatDiffuse, sizeof(u8)*3);
    file->VarArray(MatAmbient, sizeof(u8)*3);
    file->VarArray(MatSpecular, sizeof(u8)*3);
    file->VarArray(MatEmission, sizeof(u8)*3);

    file->Bool32(&UseShininessTable);
    file->VarArray(ShininessTable, 128*sizeof(u8));

    file->Bool32(&AbortFrame);
    file->Bool32(&GeometryEnabled);
    file->Bool32(&RenderingEnabled);
    file->Var32(&PolygonMode);
    file->Var32(&PolygonAttr);
    file->Var32(&CurPolygonAttr);
    file->Var32(&TexParam);
    file->Var32(&TexPalette);

    // The wide list has its own section, written only when on or a bank exceeds GP3D, so old states still match.
    bool wideSection = file->Saving ? (WideListOn || WideSavestateExtra(renderList, renderNumPolygons)) : file->HasSection("GP3W");
    if (wideSection)
        DoWideSavestate(file, renderList, renderNumPolygons);
    // A loaded list is the wide list's if longer than the DS's, uses vertices past theirs, or the list is on.
    if (!file->Saving)
    {
        RenderWideList = WideListOn || RenderNumPolygons > NativePolygonRAMSize;
        for (u32 i = 0; wideSection && !RenderWideList && i < RenderNumPolygons; i++)
        {
            const Polygon* poly = RenderPolygonRAM[i];
            for (u32 j = 0; poly && j < poly->NumVertices && j < 10; j++)
            {
                if (poly->Vertices[j] && (u32)(poly->Vertices[j] - &VertexRAM[0]) % VertexRAMSize >= NativeVertexRAMSize)
                    RenderWideList = true;
            }
        }
    }

    RenderFrameIdentical = false;
    // The state's scene is not the one the renderers drew, so the first VBlank must not call it identical.
    if (!file->Saving)
        MarkRenderStateReplaced();
    if (softRenderer && softRenderer->IsThreaded())
    {
        softRenderer->EnableRenderThread();
    }
}

// How far into each bank a savestate needs: the scene being built, last strip polygon, render list.
void GPU3D::WideSavestateHighWater(const RenderList* renderList, u32 renderNumPolygons, u32 polygons[2], u32 vertices[2]) const noexcept
{
    polygons[0] = polygons[1] = vertices[0] = vertices[1] = 0;
    polygons[CurRAMBank ? 1 : 0] = NumPolygons;
    vertices[CurRAMBank ? 1 : 0] = NumVertices;
    auto note = [&](const Polygon* poly)
    {
        u32 index = (u32)(poly - &PolygonRAM[0]);
        if (index >= PolygonRAMSize * 2)
            return;
        u32 bank = index / PolygonRAMSize;
        polygons[bank] = std::max(polygons[bank], index % PolygonRAMSize + 1);
        for (u32 j = 0; j < poly->NumVertices && j < 10; j++)
        {
            u32 vertex = poly->Vertices[j] ? (u32)(poly->Vertices[j] - &VertexRAM[0]) : UINT32_MAX;
            if (vertex < VertexRAMSize * 2)
                vertices[vertex / VertexRAMSize] = std::max(vertices[vertex / VertexRAMSize], vertex % VertexRAMSize + 1);
        }
    };
    for (u32 i = 0; i < NumPolygons && i < PolygonRAMSize; i++)
        note(&CurPolygonRAM[i]);
    if (LastStripPolygon)
        note(LastStripPolygon);
    for (u32 i = 0; i < renderNumPolygons && i < PolygonRAMSize; i++)
    {
        if ((*renderList)[i])
            note((*renderList)[i]);
    }
}

// whether a bank holds more than GP3D's layout can
bool GPU3D::WideSavestateExtra(const RenderList* renderList, u32 renderNumPolygons) const noexcept
{
    u32 polygons[2], vertices[2];
    WideSavestateHighWater(renderList, renderNumPolygons, polygons, vertices);
    return polygons[0] > NativePolygonRAMSize || polygons[1] > NativePolygonRAMSize
        || vertices[0] > NativeVertexRAMSize || vertices[1] > NativeVertexRAMSize;
}

void GPU3D::DoWideSavestate(Savestate* file, const RenderList* renderList, u32 renderNumPolygons) noexcept
{
    file->Section("GP3W");

    u32 version = 3;
    file->Var32(&version);
    if (version != 2 && version != 3)
        return;

    // the scalars, as members when saving and checked before they're kept when loading
    struct
    {
        u32 WideList, NativePolygons, NativeVertices, NativeStripVerts, NativeStripClipped, WingPolygons, WingVertices;
        s32 NativeX[4];
        s32 NativeY[4];
        u32 Margin;
        u32 Extra;
        u32 Vertices, Polygons, OpaquePolygons, RenderPolygons;
        u32 BankPolygons[2], BankVertices[2];
        u32 LastStrip;
    } w {};
    if (file->Saving)
    {
        w.WideList = WideListOn ? 1 : 0;
        w.NativePolygons = NativeNumPolygons;
        w.NativeVertices = NativeNumVertices;
        w.NativeStripVerts = NativeStripVerts;
        w.NativeStripClipped = NativeStripClipped;
        w.WingPolygons = WingNumPolygons;
        w.WingVertices = WingNumVertices;
        memcpy(w.NativeX, TempVertexNativeX, sizeof(w.NativeX));
        memcpy(w.NativeY, TempVertexNativeY, sizeof(w.NativeY));
        w.Margin = (u32)ViewMargin;
        WideSavestateHighWater(renderList, renderNumPolygons, w.BankPolygons, w.BankVertices);
        w.Extra = w.BankPolygons[0] > NativePolygonRAMSize || w.BankPolygons[1] > NativePolygonRAMSize
            || w.BankVertices[0] > NativeVertexRAMSize || w.BankVertices[1] > NativeVertexRAMSize;
        w.Vertices = NumVertices;
        w.Polygons = NumPolygons;
        w.OpaquePolygons = NumOpaquePolygons;
        w.RenderPolygons = renderNumPolygons;
        w.LastStrip = LastStripPolygon ? (u32)(LastStripPolygon - &PolygonRAM[0]) : UINT32_MAX;
    }

    file->Var32(&w.WideList);
    file->Var32(&w.NativePolygons);
    file->Var32(&w.NativeVertices);
    file->Var32(&w.NativeStripVerts);
    file->Var32(&w.NativeStripClipped);
    file->Var32(&w.WingPolygons);
    file->Var32(&w.WingVertices);
    file->VarArray(w.NativeX, sizeof(w.NativeX));
    if (version >= 3)
    {
        file->VarArray(w.NativeY, sizeof(w.NativeY));
        file->Var32(&w.Margin);
    }
    else
    {
        for (int i = 0; i < 4; i++)
            w.NativeY[i] = TempVertexBuffer[i].Position[1];
        w.Margin = 0;
    }
    file->Var32(&w.Extra);

    auto fail = [file]() { file->Error = true; };
    if (!file->Saving && (file->Error || w.WideList > 1 || w.Extra > 1 || w.Margin > (u32)WideMelon::MaxMargin
        || w.NativePolygons > NativePolygonRAMSize || w.NativeVertices > NativeVertexRAMSize || w.NativeStripVerts > 10
        || w.WingPolygons > NativePolygonRAMSize || w.WingVertices > NativeVertexRAMSize))
        return fail();

    // the vertex indices of every polygon up to the high-water marks, bank 0's then bank 1's, as loaded
    std::vector<u32> vertexIndices;
    if (w.Extra)
    {
        file->Var32(&w.Vertices);
        file->Var32(&w.Polygons);
        file->Var32(&w.OpaquePolygons);
        file->Var32(&w.RenderPolygons);
        for (u32 bank = 0; bank < 2; bank++)
        {
            file->Var32(&w.BankPolygons[bank]);
            file->Var32(&w.BankVertices[bank]);
        }
        const u32 cur = CurRAMBank ? 1 : 0;
        if (!file->Saving && (file->Error || CurRAMBank > 1
            || w.BankPolygons[0] > PolygonRAMSize || w.BankPolygons[1] > PolygonRAMSize
            || w.BankVertices[0] > VertexRAMSize || w.BankVertices[1] > VertexRAMSize
            || w.Polygons > w.BankPolygons[cur] || w.Vertices > w.BankVertices[cur]
            || w.OpaquePolygons > w.Polygons || w.RenderPolygons > PolygonRAMSize))
            return fail();

        if (!file->Saving)
            vertexIndices.resize((size_t)(w.BankPolygons[0] + w.BankPolygons[1]) * 10);
        size_t next = 0;
        for (u32 bank = 0; bank < 2; bank++)
        {
            // past GP3D's, which nothing points at yet: loaded in place
            for (u32 i = NativeVertexRAMSize; i < w.BankVertices[bank]; i++)
                VertexRAM[bank * VertexRAMSize + i].DoSavestate(file);
            for (u32 i = NativePolygonRAMSize; i < w.BankPolygons[bank]; i++)
                PolygonFieldsSavestate(&PolygonRAM[bank * PolygonRAMSize + i], file);

            for (u32 i = 0; i < w.BankPolygons[bank]; i++)
            {
                const Polygon* poly = &PolygonRAM[bank * PolygonRAMSize + i];
                for (int j = 0; j < 10; j++)
                {
                    u32 index = (file->Saving && poly->Vertices[j]) ? (u32)(poly->Vertices[j] - &VertexRAM[0]) : UINT32_MAX;
                    file->Var32(&index);
                    if (!file->Saving)
                        vertexIndices[next++] = index;
                }
            }
        }

        if (!file->Saving && file->Error)
            return fail();
        // every polygon drawn with vertices that are there
        next = 0;
        for (u32 bank = 0; !file->Saving && bank < 2; bank++)
        {
            for (u32 i = 0; i < w.BankPolygons[bank]; i++, next += 10)
            {
                const Polygon& poly = PolygonRAM[bank * PolygonRAMSize + i];
                if (poly.NumVertices > 10)
                    return fail();
                for (u32 j = 0; j < 10; j++)
                {
                    u32 index = vertexIndices[next + j];
                    if ((index == UINT32_MAX && j < poly.NumVertices) || (index != UINT32_MAX && index >= VertexRAMSize * 2))
                        return fail();
                }
            }
        }
    }

    // a polygon index inside what was saved of its bank
    auto savedPolygon = [&](u32 index) { return index < PolygonRAMSize * 2 && index % PolygonRAMSize < w.BankPolygons[index / PolygonRAMSize]; };
    std::vector<u32> renderIndices;
    if (w.Extra)
    {
        if (!file->Saving)
            renderIndices.resize(w.RenderPolygons);
        for (u32 i = 0; i < w.RenderPolygons; i++)
        {
            const Polygon* p = file->Saving ? (*renderList)[i] : nullptr;
            u32 index = p ? (u32)(p - &PolygonRAM[0]) : UINT32_MAX;
            file->Var32(&index);
            if (!file->Saving)
                renderIndices[i] = index;
        }
        file->Var32(&w.LastStrip);

        if (!file->Saving)
        {
            if (file->Error || (w.LastStrip != UINT32_MAX && !savedPolygon(w.LastStrip)))
                return fail();
            // a render list has no holes before its count
            for (u32 index : renderIndices)
            {
                if (!savedPolygon(index))
                    return fail();
            }
        }
    }

    if (file->Saving)
        return;

    // all checked: the state's from here on
    WideListOn = w.WideList != 0;
    NativeNumPolygons = w.NativePolygons;
    NativeNumVertices = w.NativeVertices;
    NativeStripVerts = w.NativeStripVerts;
    NativeStripClipped = w.NativeStripClipped;
    WingNumPolygons = w.WingPolygons;
    WingNumVertices = w.WingVertices;
    memcpy(TempVertexNativeX, w.NativeX, sizeof(TempVertexNativeX));
    memcpy(TempVertexNativeY, w.NativeY, sizeof(TempVertexNativeY));
    if (!w.Extra)
        return;

    NumVertices = w.Vertices;
    NumPolygons = w.Polygons;
    // counted again, as VBlank puts the translucent ones from there on (the saved one is the same count)
    NumOpaquePolygons = 0;
    for (u32 i = 0; i < NumPolygons; i++)
        NumOpaquePolygons += !CurPolygonRAM[i].Translucent;
    size_t next = 0;
    for (u32 bank = 0; bank < 2; bank++)
    {
        for (u32 i = 0; i < w.BankPolygons[bank]; i++, next += 10)
        {
            Polygon* poly = &PolygonRAM[bank * PolygonRAMSize + i];
            for (u32 j = 0; j < 10; j++)
            {
                u32 index = vertexIndices[next + j];
                poly->Vertices[j] = index == UINT32_MAX ? nullptr : &VertexRAM[index];
            }
            LoadedPolygonDegenerate(poly);
        }
    }
    for (u32 i = 0; i < w.RenderPolygons; i++)
        RenderPolygonRAM[i] = renderIndices[i] == UINT32_MAX ? nullptr : &PolygonRAM[renderIndices[i]];
    RenderNumPolygons = w.RenderPolygons;
    LastStripPolygon = w.LastStrip == UINT32_MAX ? nullptr : &PolygonRAM[w.LastStrip];
}

}
