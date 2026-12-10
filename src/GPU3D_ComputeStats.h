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

#ifndef GPU3D_COMPUTESTATS_H
#define GPU3D_COMPUTESTATS_H

namespace melonDS::ComputePass
{
// What the compute GPU timers tell apart: RenderFrame passes, then the GL compositor's parts.
enum
{
    Clear, Interp, Bin, Offs, Sort, Rast, Depth, Final,
    Comp, CompExtra,
    CompHires, CompShadowObj, CompUpload, CompFilter, CompShadow, CompWings, CompHiCap,
    Count,
    FirstBlit = Comp,
};
}

#ifdef MELONADE_DEBUG_TOOLS

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

#include "PlatformOGL.h"
// a PC build's GL header names its own lookup (desktop/gl/pc_gl.h), Android has EGL's
#ifndef MELONDS_GL_GET_PROC_ADDRESS
#include <EGL/egl.h>
#define MELONDS_GL_GET_PROC_ADDRESS eglGetProcAddress
#endif
#include <GLES2/gl2ext.h>

#include "types.h"
#include "Platform.h"
#include "PlatformOGL.h"

namespace melonDS
{

struct ComputeStats
{
    static constexpr int SetCount = 16;
    // A render uses 8 queries and a Blit up to 11.
    static constexpr int SetQueries = 12;
    static_assert(ComputePass::Count <= 32, "the passes a set ran are a u32 mask");

    struct QuerySet
    {
        GLuint Query[SetQueries] {};
        u8 Pass[SetQueries] {};
        int Count = 0;
        bool Blit = false;
        bool Pending = false;
    };

    // zeroed with every log line
    struct Counters
    {
        u32 Frames = 0, Skipped = 0;
        u64 Polys = 0, Variants = 0, RastDispatches = 0;
        u32 TimedRenders = 0, TimedBlits = 0, Untimed = 0, Disjoint = 0;
        u64 PassNs[ComputePass::Count] {};
        // the timed sets each pass ran in
        u32 PassSets[ComputePass::Count] {};

        u32 PeakWanted = 0, PeakBound = 0, PeakXSpans = 0, PeakYSpans = 0, PeakVariants = 0, PeakPolys = 0;
        u32 Overflowed = 0, Cut = 0, PastRoom = 0, PastBound = 0;
    };

    // the switches as they were when this was made; Sync is never on with the other two
    const bool WantTimers, WantPeaks, Sync;
    // the queries exist. false without the extension
    bool Timers = false;
    Counters Sec;

    ComputeStats(bool timers, bool peaks, bool sync) : WantTimers(timers), WantPeaks(peaks), Sync(sync)
    {
        Timers = timers && InitTimers();
    }

    ComputeStats(const ComputeStats&) = delete;
    ComputeStats& operator=(const ComputeStats&) = delete;

    ~ComputeStats()
    {
        if (!Timers)
            return;

        End();
        for (QuerySet& set : Sets)
            DeleteQueries(SetQueries, set.Query);
    }

    // at the start of every RenderFrame
    void FrameStart(s64 now, int scale, int tileSize, u32 maxWorkTiles, u32 workTileRoom, u32 maxXSpans, u32 xSpanRoom,
                    u32 maxYSpans, u32 maxVariants)
    {
        if (Timers)
            Collect();

        if (LogStartNs == 0)
            LogStartNs = now;
        if (now - LogStartNs < 1000000000)
            return;

        if (Timers || Sync)
            LogTimes(scale, tileSize);
        if (WantPeaks)
        {
            Platform::Log(Platform::LogLevel::Info, "COMPPEAK frames=%u worktiles=%u/%u wanted=%u overflow=%u bound=%u "
                "room=%u pastroom=%u pastbound=%u xspans=%u/%u xroom=%u yspans=%u/%u variants=%u/%u polys=%u cut=%u "
                "scale=%d tile=%d\n",
                Sec.Frames, std::min(Sec.PeakWanted, maxWorkTiles), maxWorkTiles, Sec.PeakWanted, Sec.Overflowed, Sec.PeakBound,
                workTileRoom, Sec.PastRoom, Sec.PastBound, Sec.PeakXSpans, maxXSpans, xSpanRoom, Sec.PeakYSpans, maxYSpans,
                Sec.PeakVariants, maxVariants, Sec.PeakPolys, Sec.Cut, scale, tileSize);
        }

        Sec = {};
        LogStartNs = now;
    }

    // a frame that renders, once its polygons are set up
    void NoteFrame(u32 polys, u32 variants, u32 rastDispatches, u32 xspans, u32 yspans, u32 bound, bool cut)
    {
        Sec.Frames++;
        Sec.Polys += polys;
        Sec.Variants += variants;
        Sec.RastDispatches += rastDispatches;
        Sec.PeakPolys = std::max(Sec.PeakPolys, polys);
        Sec.PeakVariants = std::max(Sec.PeakVariants, variants);
        Sec.PeakXSpans = std::max(Sec.PeakXSpans, xspans);
        Sec.PeakYSpans = std::max(Sec.PeakYSpans, yspans);
        Sec.PeakBound = std::max(Sec.PeakBound, bound);
        Sec.Cut += cut;
    }

    // What binning asked for against the frame's capacity: the most written, the room, the CPU bound.
    void NoteWorkTiles(u32 wanted, u32 maxWorkTiles, u32 workTileRoom, u32 bound)
    {
        Sec.PeakWanted = std::max(Sec.PeakWanted, wanted);
        Sec.Overflowed += wanted > maxWorkTiles;
        Sec.PastRoom += std::min(wanted, maxWorkTiles) > workTileRoom;
        Sec.PastBound += wanted > bound;
    }

    // the queries of one RenderFrame or one Blit, from here to EndSet
    void BeginSet(bool blit)
    {
        if (Sync)
        {
            SyncOpen = true;
            SyncBlit = blit;
            SyncPass = -1;
            SyncSeen = 0;
            return;
        }
        if (!Timers)
            return;

        QuerySet& set = Sets[Head];
        if (set.Pending)
        {
            // the GPU is a whole ring behind
            Sec.Untimed++;
            return;
        }
        set.Count = 0;
        set.Blit = blit;
        Open = true;
    }

    // ends the pass before it. outside of a set it only does that
    void Begin(int pass)
    {
        if (Sync)
        {
            SyncMark(pass);
            return;
        }

        End();
        if (!Open)
            return;

        QuerySet& set = Sets[Head];
        if (set.Count == SetQueries)
            return;
        set.Pass[set.Count] = (u8)pass;
        BeginQuery(GL_TIME_ELAPSED_EXT, set.Query[set.Count++]);
        Active = true;
    }

    void End()
    {
        if (Sync)
            SyncMark(-1);
        if (Active)
        {
            EndQuery(GL_TIME_ELAPSED_EXT);
            Active = false;
        }
    }

    void EndSet()
    {
        End();
        if (SyncOpen)
        {
            SyncOpen = false;
            if (SyncBlit)
                Sec.TimedBlits++;
            else
                Sec.TimedRenders++;
        }
        if (!Open)
            return;

        Open = false;
        QuerySet& set = Sets[Head];
        if (set.Count == 0)
            return;
        set.Pending = true;
        Head = (Head + 1) % SetCount;
    }

private:
    // GL_EXT_disjoint_timer_query's entry points, which the NDK's libGLESv3 doesn't export
    PFNGLGENQUERIESEXTPROC GenQueries = nullptr;
    PFNGLDELETEQUERIESEXTPROC DeleteQueries = nullptr;
    PFNGLBEGINQUERYEXTPROC BeginQuery = nullptr;
    PFNGLENDQUERYEXTPROC EndQuery = nullptr;
    PFNGLGETQUERYIVEXTPROC GetQueryiv = nullptr;
    PFNGLGETQUERYOBJECTUIVEXTPROC GetQueryObjectuiv = nullptr;
    PFNGLGETQUERYOBJECTUI64VEXTPROC GetQueryObjectui64v = nullptr;

    // the pending sets run from Tail up to Head, in the order the GPU gets them
    QuerySet Sets[SetCount];
    int Head = 0, Tail = 0;
    bool Open = false;
    bool Active = false;
    s64 LogStartNs = 0;

    // Sync: the pass being timed, -1 for none, and when the glFinish before it returned
    bool SyncOpen = false, SyncBlit = false;
    int SyncPass = -1;
    s64 SyncStartNs = 0;
    // the passes the open set has run, for Counters::PassSets
    u32 SyncSeen = 0;

    // Waits for the GPU so the pass before ends; the first of a set has no pass before it.
    void SyncMark(int pass)
    {
        if (!SyncOpen || (pass < 0 && SyncPass < 0))
            return;

        glFinish();
        s64 now = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        if (SyncPass >= 0)
            Sec.PassNs[SyncPass] += (u64)(now - SyncStartNs);
        if (pass >= 0 && !(SyncSeen & (1u << pass)))
        {
            SyncSeen |= 1u << pass;
            Sec.PassSets[pass]++;
        }
        SyncPass = pass;
        SyncStartNs = now;
    }

    template <typename T>
    static bool Load(T& function, const char* name)
    {
        function = reinterpret_cast<T>(MELONDS_GL_GET_PROC_ADDRESS(name));
        return function != nullptr;
    }

    bool InitTimers()
    {
        const char* extensions = (const char*)glGetString(GL_EXTENSIONS);
        if (!extensions || !strstr(extensions, "GL_EXT_disjoint_timer_query"))
        {
            Platform::Log(Platform::LogLevel::Warn, "COMPTIME: no GL_EXT_disjoint_timer_query, staying off\n");
            return false;
        }

        bool loaded = Load(GenQueries, "glGenQueriesEXT");
        loaded &= Load(DeleteQueries, "glDeleteQueriesEXT");
        loaded &= Load(BeginQuery, "glBeginQueryEXT");
        loaded &= Load(EndQuery, "glEndQueryEXT");
        loaded &= Load(GetQueryiv, "glGetQueryivEXT");
        loaded &= Load(GetQueryObjectuiv, "glGetQueryObjectuivEXT");
        loaded &= Load(GetQueryObjectui64v, "glGetQueryObjectui64vEXT");
        // a driver can list the extension and still count no bits
        GLint bits = 0;
        if (loaded)
            GetQueryiv(GL_TIME_ELAPSED_EXT, GL_QUERY_COUNTER_BITS_EXT, &bits);
        if (bits <= 0)
        {
            Platform::Log(Platform::LogLevel::Warn, "COMPTIME: GL_TIME_ELAPSED_EXT can't be used (loaded=%d bits=%d), staying off\n",
                loaded ? 1 : 0, bits);
            return false;
        }

        for (QuerySet& set : Sets)
            GenQueries(SetQueries, set.Query);

        // reading the flag clears it, so what happened before the first query doesn't count
        GLint disjoint = 0;
        glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint);
        return true;
    }

    // reads the sets the GPU has finished, oldest first, and never waits for one
    void Collect()
    {
        bool checked = false;
        while (Sets[Tail].Pending)
        {
            QuerySet& set = Sets[Tail];
            GLuint available = 0;
            GetQueryObjectuiv(set.Query[set.Count - 1], GL_QUERY_RESULT_AVAILABLE_EXT, &available);
            if (!available)
                break;

            if (!checked)
            {
                // A disjoint operation (the GPU changing its clock) makes any unread times wrong.
                GLint disjoint = 0;
                glGetIntegerv(GL_GPU_DISJOINT_EXT, &disjoint);
                checked = true;
                if (disjoint)
                {
                    for (QuerySet& pending : Sets)
                        pending.Pending = false;
                    Tail = Head;
                    Sec.Disjoint++;
                    break;
                }
            }

            u32 seen = 0;
            for (int i = 0; i < set.Count; i++)
            {
                GLuint64 ns = 0;
                GetQueryObjectui64v(set.Query[i], GL_QUERY_RESULT_EXT, &ns);
                Sec.PassNs[set.Pass[i]] += ns;
                seen |= 1u << set.Pass[i];
            }
            for (int pass = 0; pass < ComputePass::Count; pass++)
                Sec.PassSets[pass] += (seen >> pass) & 1;
            if (set.Blit)
                Sec.TimedBlits++;
            else
                Sec.TimedRenders++;

            set.Pending = false;
            Tail = (Tail + 1) % SetCount;
        }
    }

    void LogTimes(int scale, int tileSize)
    {
        double perRender = Sec.TimedRenders ? 1e-6 / Sec.TimedRenders : 0.0;
        double perBlit = Sec.TimedBlits ? 1e-6 / Sec.TimedBlits : 0.0;
        double perFrame = Sec.Frames ? 1.0 / Sec.Frames : 0.0;
        double ms[ComputePass::Count];
        double total = 0.0;
        for (int i = 0; i < ComputePass::Count; i++)
        {
            ms[i] = Sec.PassNs[i] * (i >= ComputePass::FirstBlit ? perBlit : perRender);
            total += ms[i];
        }

        char tail[96];
        if (Sync)
            snprintf(tail, sizeof(tail), "rastdispatches=%.1f blits=%u", Sec.RastDispatches * perFrame, Sec.TimedBlits);
        else
            snprintf(tail, sizeof(tail), "timed=%u blits=%u untimed=%u disjoint=%u", Sec.TimedRenders, Sec.TimedBlits,
                Sec.Untimed, Sec.Disjoint);

        using namespace ComputePass;
        // comp and compx as they were before the compositor's parts were split out
        double comp = ms[Comp] + ms[CompHires];
        double compx = 0.0;
        for (int i = CompExtra; i < Count; i++)
            compx += i == CompHires ? 0.0 : ms[i];
        const u32* n = Sec.PassSets;
        Platform::Log(Platform::LogLevel::Info, "%s frames=%u skipped=%u clear=%.3f interp=%.3f bin=%.3f offs=%.3f "
            "sort=%.3f rast=%.3f depth=%.3f final=%.3f comp=%.3f compx=%.3f total=%.3f polys=%.0f variants=%.1f "
            "scale=%d tile=%d %s comp_hd=%.3f comp_hd_n=%u cx_misc=%.3f cx_sobj=%.3f cx_sobj_n=%u cx_up=%.3f cx_up_n=%u "
            "cx_filter=%.3f cx_filter_n=%u cx_shadow=%.3f cx_shadow_n=%u cx_wings=%.3f cx_wings_n=%u cx_hicap=%.3f "
            "cx_hicap_n=%u\n",
            Sync ? "COMPSYNC" : "COMPTIME", Sec.Frames, Sec.Skipped, ms[Clear], ms[Interp], ms[Bin], ms[Offs], ms[Sort],
            ms[Rast], ms[Depth], ms[Final], comp, compx, total, Sec.Polys * perFrame, Sec.Variants * perFrame,
            scale, tileSize, tail, ms[CompHires], n[CompHires], ms[CompExtra], ms[CompShadowObj], n[CompShadowObj],
            ms[CompUpload], n[CompUpload], ms[CompFilter], n[CompFilter], ms[CompShadow], n[CompShadow], ms[CompWings],
            n[CompWings], ms[CompHiCap], n[CompHiCap]);
    }
};

}

#endif

#endif
