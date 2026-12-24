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

// Headless SWI logging harness; Usage() lists the options.

#include <stdio.h>
#include <stdarg.h>
#include <string.h>
#include <stdlib.h>
#include <string>
#include <memory>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <unordered_set>
#include <filesystem>

#include "NDS.h"
#include "DSi.h"
#include "DSi_NAND.h"
#include "NDSCart.h"
#include "Args.h"
#include "SPI_Firmware.h"
#include "FreeBIOS.h"
#include "GPU.h"
#include "GPU_2DStats.h"
#include "GPU_Shadow2D.h"
#include "GPU3D_Soft.h"
#include "Savestate.h"
#include "Platform.h"
#include "HarnessLog.h"
#include "WideCheck.h"
#include "Shadow2DReplay.h"
#include "xxhash/xxhash.h"

using namespace melonDS;

namespace
{
FILE* CoreLog = nullptr;
bool CoreLogEnabled = true; // --no-core-log
bool StopRequested = false;
FILE* StatsLog = nullptr;   // --stats2d: the GPU2DSTATS lines, each after the frame it ends at
FILE* Hash2DLog = nullptr;  // --hash2d: the HASH2D lines
FILE* Hash3DLog = nullptr;  // --hash3d: the HASH3D lines (software 3D)
u32 CurFrame = 0;
}

namespace melonDS::Platform
{

void SignalStop(StopReason reason, void* userdata)
{
    fprintf(stderr, "emulator stopped, reason %d\n", (int)reason);
    StopRequested = true;
}

static std::string ModeString(FileMode mode, bool exists)
{
    std::string str;
    if (mode & FileMode::Append)
        str = (mode & FileMode::Read) ? "a+" : "a";
    else if (mode & FileMode::Write)
    {
        if ((mode & FileMode::Preserve) && exists)
            str = "r+";
        else
            str = (mode & FileMode::Read) ? "w+" : "w";
    }
    else
        str = "r";

    if (!(mode & FileMode::Text))
        str += 'b';
    return str;
}

std::string GetLocalFilePath(const std::string& filename)
{
    return filename;
}

FileHandle* OpenFile(const std::string& path, FileMode mode)
{
    if ((mode & (FileMode::ReadWrite | FileMode::Append)) == FileMode::None)
        return nullptr;

    bool exists = FileExists(path);
    if ((mode & FileMode::NoCreate) && !exists && (mode & FileMode::Write))
        return nullptr;

    FILE* f = fopen(path.c_str(), ModeString(mode, exists).c_str());
    return reinterpret_cast<FileHandle*>(f);
}

FileHandle* OpenLocalFile(const std::string& path, FileMode mode)
{
    return OpenFile(GetLocalFilePath(path), mode);
}

bool FileExists(const std::string& name)
{
    FILE* f = fopen(name.c_str(), "rb");
    if (!f) return false;
    fclose(f);
    return true;
}

bool LocalFileExists(const std::string& name)
{
    return FileExists(GetLocalFilePath(name));
}

bool CheckFileWritable(const std::string& filepath)
{
    FILE* f = fopen(filepath.c_str(), "ab");
    if (!f) return false;
    fclose(f);
    return true;
}

bool CheckLocalFileWritable(const std::string& filepath)
{
    return CheckFileWritable(GetLocalFilePath(filepath));
}

bool CloseFile(FileHandle* file)
{
    return fclose(reinterpret_cast<FILE*>(file)) == 0;
}

bool IsEndOfFile(FileHandle* file)
{
    return feof(reinterpret_cast<FILE*>(file)) != 0;
}

bool FileReadLine(char* str, int count, FileHandle* file)
{
    return fgets(str, count, reinterpret_cast<FILE*>(file)) != nullptr;
}

u64 FilePosition(FileHandle* file)
{
    return (u64)ftello64(reinterpret_cast<FILE*>(file));
}

bool FileSeek(FileHandle* file, s64 offset, FileSeekOrigin origin)
{
    int stdorigin = SEEK_SET;
    switch (origin)
    {
    case FileSeekOrigin::Start: stdorigin = SEEK_SET; break;
    case FileSeekOrigin::Current: stdorigin = SEEK_CUR; break;
    case FileSeekOrigin::End: stdorigin = SEEK_END; break;
    }
    return fseeko64(reinterpret_cast<FILE*>(file), offset, stdorigin) == 0;
}

void FileRewind(FileHandle* file)
{
    rewind(reinterpret_cast<FILE*>(file));
}

u64 FileRead(void* data, u64 size, u64 count, FileHandle* file)
{
    return fread(data, size, count, reinterpret_cast<FILE*>(file));
}

bool FileFlush(FileHandle* file)
{
    return fflush(reinterpret_cast<FILE*>(file)) == 0;
}

u64 FileWrite(const void* data, u64 size, u64 count, FileHandle* file)
{
    return fwrite(data, size, count, reinterpret_cast<FILE*>(file));
}

u64 FileWriteFormatted(FileHandle* file, const char* fmt, ...)
{
    va_list args;
    va_start(args, fmt);
    int ret = vfprintf(reinterpret_cast<FILE*>(file), fmt, args);
    va_end(args);
    return ret < 0 ? 0 : (u64)ret;
}

u64 FileLength(FileHandle* file)
{
    FILE* f = reinterpret_cast<FILE*>(file);
    s64 pos = ftello64(f);
    fseeko64(f, 0, SEEK_END);
    s64 len = ftello64(f);
    fseeko64(f, pos, SEEK_SET);
    return (u64)len;
}

void Log(LogLevel level, const char* fmt, ...)
{
    va_list args;
    if (StatsLog && strncmp(fmt, "GPU2DSTATS", 10) == 0)
    {
        fprintf(StatsLog, "frame=%u ", CurFrame + 1);
        va_start(args, fmt);
        vfprintf(StatsLog, fmt, args);
        va_end(args);
        return;
    }
    if (Hash2DLog && strncmp(fmt, "HASH2D", 6) == 0)
    {
        va_start(args, fmt);
        vfprintf(Hash2DLog, fmt, args);
        va_end(args);
        return;
    }
    if (Hash3DLog && strncmp(fmt, "HASH3D", 6) == 0)
    {
        va_start(args, fmt);
        vfprintf(Hash3DLog, fmt, args);
        va_end(args);
        return;
    }
    if (!CoreLogEnabled) return;
    va_start(args, fmt);
    vfprintf(CoreLog ? CoreLog : stderr, fmt, args);
    va_end(args);
}

struct Thread
{
    std::thread Handle;
};

Thread* Thread_Create(std::function<void()> func, const char* name)
{
    Thread* thread = new Thread();
    thread->Handle = std::thread(std::move(func));
    return thread;
}

void Thread_Free(Thread* thread)
{
    if (thread->Handle.joinable()) thread->Handle.detach();
    delete thread;
}

void Thread_Wait(Thread* thread)
{
    if (thread->Handle.joinable()) thread->Handle.join();
}

void ShaderCompileProgress(int current, int count) {}

struct Semaphore
{
    std::mutex Lock;
    std::condition_variable Cond;
    int Count = 0;
};

Semaphore* Semaphore_Create()
{
    return new Semaphore();
}

void Semaphore_Free(Semaphore* sema)
{
    delete sema;
}

void Semaphore_Reset(Semaphore* sema)
{
    std::lock_guard<std::mutex> lock(sema->Lock);
    sema->Count = 0;
}

void Semaphore_Wait(Semaphore* sema)
{
    std::unique_lock<std::mutex> lock(sema->Lock);
    sema->Cond.wait(lock, [sema]() { return sema->Count > 0; });
    sema->Count--;
}

bool Semaphore_TryWait(Semaphore* sema, int timeout_ms)
{
    std::unique_lock<std::mutex> lock(sema->Lock);
    if (timeout_ms == 0)
    {
        if (sema->Count <= 0) return false;
    }
    else if (!sema->Cond.wait_for(lock, std::chrono::milliseconds(timeout_ms), [sema]() { return sema->Count > 0; }))
        return false;
    sema->Count--;
    return true;
}

void Semaphore_Post(Semaphore* sema, int count)
{
    {
        std::lock_guard<std::mutex> lock(sema->Lock);
        sema->Count += count;
    }
    sema->Cond.notify_all();
}

struct Mutex
{
    std::mutex Lock;
};

Mutex* Mutex_Create()
{
    return new Mutex();
}

void Mutex_Free(Mutex* mutex)
{
    delete mutex;
}

void Mutex_Lock(Mutex* mutex)
{
    mutex->Lock.lock();
}

void Mutex_Unlock(Mutex* mutex)
{
    mutex->Lock.unlock();
}

bool Mutex_TryLock(Mutex* mutex)
{
    return mutex->Lock.try_lock();
}

void Sleep(u64 usecs)
{
    std::this_thread::sleep_for(std::chrono::microseconds(usecs));
}

u64 GetMSCount()
{
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

u64 GetUSCount()
{
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// saves are thrown away so both runs start from the same blank save
void WriteNDSSave(const u8* savedata, u32 savelen, u32 writeoffset, u32 writelen, void* userdata) {}
void WriteGBASave(const u8* savedata, u32 savelen, u32 writeoffset, u32 writelen, void* userdata) {}
void SyncNDSSave(const u8* savedata, u32 savelen, void* userdata) {}
void SyncGBASave(const u8* savedata, u32 savelen, void* userdata) {}
void WriteFirmware(const Firmware& firmware, u32 writeoffset, u32 writelen, void* userdata) {}
void WriteDateTime(int year, int month, int day, int hour, int minute, int second, void* userdata) {}

void MP_Begin(void* userdata) {}
void MP_End(void* userdata) {}
int MP_SendPacket(u8* data, int len, u64 timestamp, void* userdata) { return 0; }
int MP_RecvPacket(u8* data, u64* timestamp, void* userdata) { return 0; }
int MP_SendCmd(u8* data, int len, u64 timestamp, void* userdata) { return 0; }
int MP_SendReply(u8* data, int len, u64 timestamp, u16 aid, void* userdata) { return 0; }
int MP_SendAck(u8* data, int len, u64 timestamp, void* userdata) { return 0; }
int MP_RecvHostPacket(u8* data, u64* timestamp, void* userdata) { return 0; }
u16 MP_RecvReplies(u8* data, u64 timestamp, u16 aidmask, void* userdata) { return 0; }

int Net_SendPacket(u8* data, int len, void* userdata) { return 0; }
int Net_RecvPacket(u8* data, void* userdata) { return 0; }

void Camera_Start(int num, void* userdata) {}
void Camera_Stop(int num, void* userdata) {}
void Camera_CaptureFrame(int num, u32* frame, int width, int height, bool yuv, void* userdata)
{
    memset(frame, 0, width * height * (yuv ? 2 : 4));
}

void Mic_Start(void* userdata) {}
void Mic_Stop(void* userdata) {}
int Mic_ReadInput(s16* data, int maxlength, void* userdata) { return 0; }

AACDecoder* AAC_Init() { return nullptr; }
void AAC_DeInit(AACDecoder* dec) {}
bool AAC_Configure(AACDecoder* dec, int frequency, int channels) { return false; }
bool AAC_DecodeFrame(AACDecoder* dec, const void* input, int inputlen, void* output, int outputlen) { return false; }

bool Addon_KeyDown(KeyType type, void* userdata) { return false; }
void Addon_RumbleStart(u32 len, void* userdata) {}
void Addon_RumbleStop(void* userdata) {}
float Addon_MotionQuery(MotionQueryType type, void* userdata) { return 0; }

DynamicLibrary* DynamicLibrary_Load(const char* lib) { return nullptr; }
void DynamicLibrary_Unload(DynamicLibrary* lib) {}
void* DynamicLibrary_LoadFunction(DynamicLibrary* lib, const char* name) { return nullptr; }

}

namespace
{

void Usage()
{
    fprintf(stderr,
        "usage: swi-harness <rom.nds> (--bios official <dir> | --bios file <dir> | --bios free)\n"
        "                   --frames N --out <dir>\n"
        "                   [--shot-every N] [--blob-max BYTES] [--blob-total BYTES] [--jit]\n"
        "  <dir> holds bios9.bin and bios7.bin; \"file\" works like \"official\" and is meant\n"
        "  for other BIOS images (for example an older FreeBIOS build)\n"
        "  --shot-every   screenshot interval in frames (default 60, 0 = last frame only)\n"
        "  --blob-max     largest SWI output saved to outputs.bin (default 4194304, 0 = none)\n"
        "  --blob-total   cap for outputs.bin (default 2147483648)\n"
        "  --jit          use the JIT (needs a build with -DSWI_HARNESS_JIT=ON)\n"
        "  --firmware     load this firmware image instead of the generated one\n"
        "                 (still direct boot; for experiments, the BIOS diff uses the generated one)\n"
        "  --tap KEY@FRAME[+N]  hold a key for 6 (or N) frames from FRAME (A B SELECT START RIGHT LEFT UP DOWN\n"
        "                 R L X Y), can be repeated\n"
        "  --touch X,Y@FRAME[+N]  touch the bottom screen at X,Y for 6 (or N) frames, can be repeated\n"
        "  --state <file> load this savestate after boot (only read)\n"
        "  --sav <file>   copy this save into the cart at boot (saves are never written)\n"
        "  --stats2d N    GPU 2D counters on (GPU_2DStats.h), a GPU2DSTATS line per engine every N frames\n"
        "                 to stats2d.log\n"
        "  --accel        draw 2D in the accelerated line format (software 3D, the wide check's 256 run),\n"
        "                 as the GL renderers get it, so the GPU 2D shadow recorder writes its blocks\n"
        "  --hash2d       log GPU::LogHash2D's HASH2D line every frame to hash2d.log\n"
        "  --hash3d       log the software 3D image's HASH3D line every frame to hash3d.log\n"
        "  --emu-log N    to compare two builds: a line of emulator state after every frame to emu.tsv, with\n"
        "                 the hash of a savestate every N frames and at the end (1 = all; a large N shows if saving\n"
        "                 itself changes anything). run both builds with the same options, then diff the files.\n"
        "                 drawn pixels are not in it, see --hash2d and --hash3d. not with --wide-check\n"
        "  --view-width W WideMelon on with the view W wide (even, 256..768, 256 = off), software 3D and WideMelon's own\n"
        "                 timing and box tests. display capture gets a fixed pattern for the 3D layer, and\n"
        "                 screenshots are unusable, as with --accel (not with --accel or --wide-check)\n"
        "  --scenestats   GPU::SceneStats 1: a SCENESTATS line once a second (wall clock) to the core log\n"
        "  --shadow2d N   the GPU 2D shadow recorder on (GPU_Shadow2D.h, mode all, with its self-check),\n"
        "                 a SHADOW2D line every N frames to shadow2d.log: lines per reason, block errors\n"
        "  --threaded2d   draw 2D on its own thread, as the app's threaded 2D setting does\n"
        "  --bnohold      GPU::EngineBNoHold on, as debug builds have it (engine B's part of held\n"
        "                 lines drawn right away, and each pass starts with its second plane clear)\n"
        "  --console dsi  DSi mode, set up like the app: --bios picks the DS-mode (NTR) BIOS, and\n"
        "                 --dsi <dir> holds the DSi bios9.bin, bios7.bin and firmware.bin\n"
        "  --dsi-bios official|free|file <dir>  the DSi (TWL) BIOS in DSi mode: the dumps in\n"
        "                 --dsi <dir> (default), our embedded TWL FreeBIOS build, or bios9.bin and\n"
        "                 bios7.bin from <dir> (e.g. freebios/build/experimental/dsi). With free or\n"
        "                 file, bios7.bin in --dsi <dir> is still read, only to hand the NAND code\n"
        "                 its ES key\n"
        "  --nand <file>  DSi NAND image; it is written to (touch calibration patch), so pass a copy\n"
        "  --nand-readonly  open the NAND read-only and skip the touch calibration patch\n"
        "                 (for programs that don't use the touch screen or the NAND)\n"
        "  --rtc Y,M,D,h,m,s  RTC date and time (default 2026,1,1,12,0,0)\n"
        "  --dump-mainram   write main RAM (game memory only) to mainram.bin at the end\n"
        "  --dump-range ADDR LEN  write LEN bytes of main RAM from ADDR (02000000h-02FFFFFFh)\n"
        "                 to range.bin at the end\n"
        "  --poke ADDR=VAL  write the 32-bit VAL to main RAM at ADDR after direct boot, before\n"
        "                 the first frame (for test ROM modes), can be repeated\n"
        "  --no-swi-log   don't write swi.jsonl and outputs.bin\n"
        "  --no-core-log  drop all core log output (no core.log); the core's unknown-I/O\n"
        "                 messages can carry values the BIOS loaded\n"
        "  --wide-check W the WideMelon check instead of an SWI log (FreeBIOS, DS mode): runs the\n"
        "                 game with the view 256 and W wide in lockstep and fails if the middle\n"
        "                 or anything the game can see differs (see WideCheck.cpp)\n"
        "  --box-test wide  with --wide-check: squeeze box tests as WideMelon does (memory is then\n"
        "                 only reported, since the game sees them)\n"
        "  --timing native  with --wide-check: time polygons as WideMelon does (by the native view's\n"
        "                 clip result) instead of alike in both runs, to check that the timing is stock\n"
        "  --wide-polys 0|1  with --wide-check: GPU::WidePolys in both runs (default 0). with 1 the wide\n"
        "                 run keeps its scene in the wide list and the game sees the native view's counts,\n"
        "                 so DISP3DCNT bit 13, those counts and the count reads have to match as well\n");
}

const char* ConsoleModeName(u16 scfgbios)
{
    // SCFG_BIOS bit 1 (ARM9) / bit 9 (ARM7) select the NTR BIOS, as set up by DSi::SetupDirectBoot
    return (scfgbios & (1<<1)) ? "NTR" : "TWL";
}

// SCFG state of a DSi, as one tab-separated line
std::string SCFGState(DSi& dsi)
{
    char buf[256];
    snprintf(buf, sizeof(buf), "SCFG_BIOS=%04X\tSCFG_EXT9=%08X\tSCFG_EXT7=%08X\tSCFG_Clock9=%04X\tSCFG_Clock7=%04X\tSCFG_MC=%08X\tSCFG_RST=%04X\tmode=%s",
        dsi.SCFG_BIOS, dsi.SCFG_EXT[0], dsi.SCFG_EXT[1], dsi.SCFG_Clock9, dsi.SCFG_Clock7, dsi.SCFG_MC, dsi.SCFG_RST,
        ConsoleModeName(dsi.SCFG_BIOS));
    return buf;
}

bool LoadDSiBIOS(const std::string& path, DSiBIOSImage& out)
{
    // handed to the emulator only, never inspected
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    bool ok = fread(out.data(), 1, out.size(), f) == out.size();
    fclose(f);

    // same as the app with the boot screen off: park the reset vector
    *(u32*)out.data() = 0xEAFFFFFE;
    return ok;
}

// Opens the NAND like the app's loadNAND, with the touch calibration patch; readonly skips the patch, so it is never written.
std::optional<DSi_NAND::NANDImage> LoadNAND(const std::string& path, const DSiBIOSImage& arm7ibios, bool readonly)
{
    Platform::FileHandle* nandfile = Platform::OpenFile(path,
        readonly ? Platform::FileMode::Read : Platform::FileMode::ReadWriteExisting);
    if (!nandfile)
        return std::nullopt;

    // the emulator takes the ES key from the ARM7i BIOS here, as in the app
    DSi_NAND::NANDImage nandimage(nandfile, &arm7ibios[0x8308]);
    if (!nandimage)
        return std::nullopt;

    if (!readonly)
    {
        auto mount = DSi_NAND::NANDMount(nandimage);
        if (!mount)
            return std::nullopt;

        DSi_NAND::DSiFirmwareSystemSettings settings {};
        if (!mount.ReadUserData(settings))
            return std::nullopt;

        settings.TouchCalibrationADC1 = {0, 0};
        settings.TouchCalibrationPixel1 = {0, 0};
        settings.TouchCalibrationADC2 = {255 << 4, 191 << 4};
        settings.TouchCalibrationPixel2 = {255, 191};
        settings.UpdateHash();

        if (!mount.ApplyUserData(settings))
            return std::nullopt;
    }

    return nandimage;
}

struct Tap
{
    u32 Frame;
    u32 Key;
    u32 Length = 6;
};

struct Touch
{
    u32 Frame, Length;
    u16 X, Y;
};

// FRAME[+N], N defaulting to 6
void ParseFrames(const std::string& str, u32& frame, u32& length)
{
    size_t plus = str.find('+');
    frame = strtoul(str.substr(0, plus).c_str(), nullptr, 0);
    length = (plus == std::string::npos) ? 6 : strtoul(str.substr(plus + 1).c_str(), nullptr, 0);
}

int KeyIndex(const std::string& name)
{
    static const char* names[] = {"A", "B", "SELECT", "START", "RIGHT", "LEFT", "UP", "DOWN", "R", "L", "X", "Y"};
    for (int i = 0; i < 12; i++)
        if (name == names[i]) return i;
    return -1;
}

bool ReadFile(const std::string& path, std::vector<u8>& out)
{
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) return false;
    fseeko64(f, 0, SEEK_END);
    s64 len = ftello64(f);
    fseeko64(f, 0, SEEK_SET);
    out.resize(len);
    bool ok = fread(out.data(), 1, len, f) == (size_t)len;
    fclose(f);
    return ok;
}

struct ScreenStats
{
    double White[2];
    u32 Colors[2];
};

// top screen above the bottom one, 32-bit BMP
ScreenStats WriteScreenshot(NDS& nds, const std::string& path)
{
    ScreenStats stats {};
    int front = nds.GPU.FrontBuffer;
    const u32* screens[2] = {nds.GPU.Framebuffer[front][0].get(), nds.GPU.Framebuffer[front][1].get()};

    const int w = 256, h = 384;
    std::vector<u32> pixels(w * h, 0);
    for (int s = 0; s < 2; s++)
    {
        if (!screens[s]) continue;
        memcpy(&pixels[s * 256 * 192], screens[s], 256 * 192 * 4);

        u32 white = 0;
        std::unordered_set<u32> colors;
        for (int i = 0; i < 256 * 192; i++)
        {
            u32 c = screens[s][i] & 0xFFFFFF;
            if ((c & 0xF0F0F0) == 0xF0F0F0) white++;
            if (colors.size() < 100000) colors.insert(c);
        }
        stats.White[s] = white / (256.0 * 192.0);
        stats.Colors[s] = (u32)colors.size();
    }

    FILE* f = fopen(path.c_str(), "wb");
    if (!f) return stats;

    u32 datasize = w * h * 4;
    u8 header[54] = {};
    header[0] = 'B'; header[1] = 'M';
    *(u32*)&header[2] = 54 + datasize;
    *(u32*)&header[10] = 54;
    *(u32*)&header[14] = 40;
    *(s32*)&header[18] = w;
    *(s32*)&header[22] = -h; // top-down rows
    *(u16*)&header[26] = 1;
    *(u16*)&header[28] = 32;
    *(u32*)&header[34] = datasize;
    fwrite(header, 1, sizeof(header), f);

    for (auto& p : pixels) p |= 0xFF000000;
    fwrite(pixels.data(), 4, pixels.size(), f);
    fclose(f);
    return stats;
}

}

int main(int argc, char** argv)
{
    std::string rompath, biosmode, biosdir, outdir, firmwarepath;
    u32 frames = 0, shotevery = 60;
    u32 blobmax = 4 * 1024 * 1024;
    u64 blobtotal = 2ull * 1024 * 1024 * 1024;
    bool jit = false;
    std::vector<Tap> taps;
    std::vector<Touch> touches;
    std::string savpath;
    u32 stats2d = 0;
    bool accel = false, hash2d = false, hash3d = false, scenestats = false, threaded2d = false, bnohold = false;
    u32 shadow2d = 0, emulog = 0;
    int viewwidth = 0;
    std::string console = "ds", dsidir, nandpath, dsibios = "official", dsibiosdir;
    bool nandreadonly = false;
    int rtc[6] = {2026, 1, 1, 12, 0, 0};
    bool dumpmainram = false;
    u32 dumpaddr = 0, dumplen = 0;
    std::vector<std::pair<u32, u32>> pokes;
    bool swilog = true;
    int widecheck = 0;
    std::string statepath, boxtest = "stock", timing = "equal";
    int widepolys = 0;

    for (int i = 1; i < argc; i++)
    {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { Usage(); exit(1); }
            return argv[++i];
        };

        if (arg == "--bios")
        {
            biosmode = next();
            if (biosmode == "official" || biosmode == "file") biosdir = next();
        }
        else if (arg == "--frames") frames = strtoul(next().c_str(), nullptr, 0);
        else if (arg == "--out") outdir = next();
        else if (arg == "--shot-every") shotevery = strtoul(next().c_str(), nullptr, 0);
        else if (arg == "--blob-max") blobmax = strtoul(next().c_str(), nullptr, 0);
        else if (arg == "--blob-total") blobtotal = strtoull(next().c_str(), nullptr, 0);
        else if (arg == "--jit") jit = true;
        else if (arg == "--firmware") firmwarepath = next();
        else if (arg == "--tap")
        {
            std::string tap = next();
            size_t at = tap.find('@');
            int key = (at == std::string::npos) ? -1 : KeyIndex(tap.substr(0, at));
            if (key < 0)
            {
                fprintf(stderr, "bad --tap %s\n", tap.c_str());
                return 1;
            }
            Tap t {0, (u32)key};
            ParseFrames(tap.substr(at + 1), t.Frame, t.Length);
            taps.push_back(t);
        }
        else if (arg == "--touch")
        {
            std::string val = next();
            size_t at = val.find('@');
            unsigned x = 0, y = 0;
            if (at == std::string::npos || sscanf(val.c_str(), "%u,%u", &x, &y) != 2 || x > 255 || y > 191)
            {
                fprintf(stderr, "bad --touch %s\n", val.c_str());
                return 1;
            }
            Touch t {0, 0, (u16)x, (u16)y};
            ParseFrames(val.substr(at + 1), t.Frame, t.Length);
            touches.push_back(t);
        }
        else if (arg == "--sav") savpath = next();
        else if (arg == "--stats2d") stats2d = strtoul(next().c_str(), nullptr, 0);
        else if (arg == "--accel") accel = true;
        else if (arg == "--hash2d") hash2d = true;
        else if (arg == "--hash3d") hash3d = true;
        else if (arg == "--emu-log")
        {
            long long n = strtoll(next().c_str(), nullptr, 0);
            emulog = (u32)n;
            if (n < 1 || n > 0xFFFFFFFFll)
            {
                fprintf(stderr, "bad --emu-log, must be 1 or more\n");
                return 1;
            }
        }
        else if (arg == "--view-width")
        {
            viewwidth = (int)strtol(next().c_str(), nullptr, 0);
            if (viewwidth < 256 || viewwidth > 768 || (viewwidth & 1))
            {
                fprintf(stderr, "bad --view-width, must be even, 256..768\n");
                return 1;
            }
        }
        else if (arg == "--scenestats") scenestats = true;
        else if (arg == "--shadow2d") shadow2d = strtoul(next().c_str(), nullptr, 0);
        else if (arg == "--threaded2d") threaded2d = true;
        else if (arg == "--bnohold") bnohold = true;
        else if (arg == "--console") console = next();
        else if (arg == "--dump-mainram") dumpmainram = true;
        else if (arg == "--dump-range")
        {
            dumpaddr = strtoul(next().c_str(), nullptr, 0);
            dumplen = strtoul(next().c_str(), nullptr, 0);
            if ((dumpaddr >> 24) != 0x02 || dumplen == 0 || dumplen > 0x1000000 - (dumpaddr & 0xFFFFFF))
            {
                fprintf(stderr, "bad --dump-range, must be inside 02000000h-02FFFFFFh\n");
                return 1;
            }
        }
        else if (arg == "--poke")
        {
            std::string val = next();
            size_t eq = val.find('=');
            u32 addr = strtoul(val.substr(0, eq).c_str(), nullptr, 0);
            if (eq == std::string::npos || (addr >> 24) != 0x02 || (addr & 3))
            {
                fprintf(stderr, "bad --poke %s, must be ADDR=VAL with an aligned main RAM address\n", val.c_str());
                return 1;
            }
            pokes.push_back({addr, (u32)strtoul(val.substr(eq + 1).c_str(), nullptr, 0)});
        }
        else if (arg == "--no-swi-log") swilog = false;
        else if (arg == "--wide-check") widecheck = (int)strtol(next().c_str(), nullptr, 0);
        else if (arg == "--state") statepath = next();
        else if (arg == "--box-test") boxtest = next();
        else if (arg == "--timing") timing = next();
        else if (arg == "--wide-polys") widepolys = (int)strtol(next().c_str(), nullptr, 0);
        else if (arg == "--no-core-log") CoreLogEnabled = false;
        else if (arg == "--dsi") dsidir = next();
        else if (arg == "--nand") nandpath = next();
        else if (arg == "--dsi-bios")
        {
            dsibios = next();
            if (dsibios == "file") dsibiosdir = next();
        }
        else if (arg == "--nand-readonly") nandreadonly = true;
        else if (arg == "--rtc")
        {
            std::string val = next();
            if (sscanf(val.c_str(), "%d,%d,%d,%d,%d,%d", &rtc[0], &rtc[1], &rtc[2], &rtc[3], &rtc[4], &rtc[5]) != 6)
            {
                fprintf(stderr, "bad --rtc %s\n", val.c_str());
                return 1;
            }
        }
        else if (arg == "-h" || arg == "--help") { Usage(); return 0; }
        else if (arg[0] == '-') { fprintf(stderr, "unknown option %s\n", arg.c_str()); Usage(); return 1; }
        else rompath = arg;
    }

    if (viewwidth && (accel || widecheck))
    {
        fprintf(stderr, "--view-width doesn't go with --accel or --wide-check, they set the width too\n");
        return 1;
    }

    if (emulog && widecheck)
    {
        fprintf(stderr, "--emu-log doesn't go with --wide-check, which writes its own log\n");
        return 1;
    }

    if (widecheck)
    {
        if (rompath.empty() || outdir.empty() || frames == 0 || widecheck < 256 || widecheck > 768 || (widecheck & 1)
            || (!biosmode.empty() && biosmode != "free") || console != "ds"
            || (boxtest != "stock" && boxtest != "wide") || (timing != "equal" && timing != "native")
            || (widepolys != 0 && widepolys != 1))
        {
            fprintf(stderr, "--wide-check needs an even width 256..768 (256 = both runs off), --frames, --out, and FreeBIOS in DS mode\n");
            return 2; // couldn't run, as RunWideCheck returns
        }
        std::filesystem::create_directories(outdir);
        if (CoreLogEnabled)
            CoreLog = fopen((outdir + "/core.log").c_str(), "w");
        WideCheckOptions opts;
        opts.RomPath = rompath;
        opts.OutDir = outdir;
        opts.StatePath = statepath;
        opts.Frames = frames;
        opts.Width = widecheck;
        opts.SqueezeBoxTest = boxtest == "wide";
        opts.EqualTiming = timing == "equal";
        opts.WidePolys = widepolys != 0;
        for (const Tap& tap : taps)
            opts.Taps.push_back({tap.Frame, tap.Key});
        memcpy(opts.RTC, rtc, sizeof(rtc));
        int ret = RunWideCheck(opts);
        if (CoreLog) fclose(CoreLog);
        return ret;
    }

    if (rompath.empty() || outdir.empty() || frames == 0 || (biosmode != "official" && biosmode != "file" && biosmode != "free")
        || (console != "ds" && console != "dsi") || (console == "dsi" && (dsidir.empty() || nandpath.empty()))
        || (dsibios != "official" && dsibios != "free" && dsibios != "file"))
    {
        Usage();
        return 1;
    }
    bool dsimode = (console == "dsi");

    std::filesystem::create_directories(outdir);
    if (CoreLogEnabled)
        CoreLog = fopen((outdir + "/core.log").c_str(), "w");

    std::vector<u8> rom;
    if (!ReadFile(rompath, rom))
    {
        fprintf(stderr, "can't read ROM %s\n", rompath.c_str());
        return 1;
    }

    NDSArgs args {};
#ifdef JIT_ENABLED
    // same defaults as the app
    args.JIT = jit ? std::make_optional(JITArgs()) : std::nullopt;
#else
    if (jit)
    {
        fprintf(stderr, "--jit needs a build with -DSWI_HARNESS_JIT=ON\n");
        return 1;
    }
    args.JIT = std::nullopt;
#endif
    args.GDB = std::nullopt;
    if (dsimode && firmwarepath.empty())
        firmwarepath = dsidir + "/firmware.bin"; // the app loads the DSi firmware dump in DSi mode

    if (firmwarepath.empty())
        args.Firmware = Firmware(0); // generated DS firmware, same for both runs
    else
    {
        Platform::FileHandle* f = Platform::OpenFile(firmwarepath, Platform::FileMode::Read);
        if (!f)
        {
            fprintf(stderr, "can't read firmware %s\n", firmwarepath.c_str());
            return 1;
        }
        args.Firmware = Firmware(f);
        Platform::CloseFile(f);
        args.Firmware.UpdateChecksums(); // what the app's customizeFirmware ends with
    }

    if (biosmode == "official" || biosmode == "file")
    {
        // the files are only handed to the emulator, never inspected
        std::vector<u8> bios9, bios7;
        if (!ReadFile(biosdir + "/bios9.bin", bios9) || bios9.size() != ARM9BIOSSize)
        {
            fprintf(stderr, "can't read %s/bios9.bin (%u bytes expected)\n", biosdir.c_str(), ARM9BIOSSize);
            return 1;
        }
        if (!ReadFile(biosdir + "/bios7.bin", bios7) || bios7.size() != ARM7BIOSSize)
        {
            fprintf(stderr, "can't read %s/bios7.bin (%u bytes expected)\n", biosdir.c_str(), ARM7BIOSSize);
            return 1;
        }
        memcpy(args.ARM9BIOS->data(), bios9.data(), ARM9BIOSSize);
        memcpy(args.ARM7BIOS->data(), bios7.data(), ARM7BIOSSize);
    }

    std::unique_ptr<NDS> nds;
    if (dsimode)
    {
        auto arm9ibios = std::make_unique<DSiBIOSImage>();
        auto arm7ibios = std::make_unique<DSiBIOSImage>();
        // The NAND is decrypted with the ES key from the official ARM7i BIOS, also with FreeBIOS (no keys): handed over, never inspected.
        auto keybios = std::make_unique<DSiBIOSImage>();
        if (!LoadDSiBIOS(dsidir + "/bios7.bin", *keybios))
        {
            fprintf(stderr, "can't read the DSi BIOS files in %s\n", dsidir.c_str());
            return 1;
        }
        if (dsibios == "free")
        {
            // our TWL FreeBIOS build, with the reset vector parked like the dumps below
            *arm9ibios = FreeBIOSGetTwlArm9();
            *arm7ibios = FreeBIOSGetTwlArm7();
            *(u32*)arm9ibios->data() = 0xEAFFFFFE;
            *(u32*)arm7ibios->data() = 0xEAFFFFFE;
        }
        else if (dsibios == "file")
        {
            // FreeBIOS image files, e.g. the experimental build (LoadDSiBIOS parks the reset vector)
            if (!LoadDSiBIOS(dsibiosdir + "/bios9.bin", *arm9ibios) || !LoadDSiBIOS(dsibiosdir + "/bios7.bin", *arm7ibios))
            {
                fprintf(stderr, "can't read the DSi BIOS files in %s\n", dsibiosdir.c_str());
                return 1;
            }
        }
        else if (!LoadDSiBIOS(dsidir + "/bios9.bin", *arm9ibios) || !LoadDSiBIOS(dsidir + "/bios7.bin", *arm7ibios))
        {
            fprintf(stderr, "can't read the DSi BIOS files in %s\n", dsidir.c_str());
            return 1;
        }

        auto nand = LoadNAND(nandpath, *keybios, nandreadonly);
        keybios.reset();
        if (!nand)
        {
            fprintf(stderr, "can't open or patch the DSi NAND %s\n", nandpath.c_str());
            return 1;
        }

        // same order and values as the app: no SD card, no full BIOS boot, DSP HLE on
        DSiArgs dsiargs {
            std::move(args),
            std::move(arm9ibios),
            std::move(arm7ibios),
            std::move(*nand),
            std::nullopt,
            false,
            true,
        };
        nds = std::make_unique<DSi>(std::move(dsiargs), nullptr);
    }
    else
        nds = std::make_unique<NDS>(std::move(args), nullptr);

    printf("console %s, NTR BIOS: %s %s (ARM9 native: %d, ARM7 native: %d), JIT %s\n", console.c_str(),
        biosmode.c_str(), biosdir.c_str(),
        nds->IsLoadedARM9BIOSKnownNative(), nds->IsLoadedARM7BIOSKnownNative(), jit ? "on" : "off");
    if (dsimode)
        printf("DSi BIOS: %s\n", dsibios == "free" ? "TWL FreeBIOS" : dsibios == "file" ? dsibiosdir.c_str() : "official dumps");

    if (accel)
    {
        // as WideCheck.cpp's 256 run: the accelerated line format with software 3D
        nds->GPU.GPU3D.WideCheck = 256;
        nds->SetRenderer3D(std::make_unique<SoftRenderer>());
    }
    if (viewwidth)
    {
        nds->GPU.GPU3D.WideCheck = viewwidth;
        nds->GPU.GPU3D.WideCheckEqualTiming = false;
        nds->GPU.GPU3D.WideCheckSqueezeBoxTest = true;
        nds->SetRenderer3D(std::make_unique<SoftRenderer>());
    }
    // before the reset, as the app sets its switches (EngineBNoHold only between games)
    if (bnohold)
        nds->GPU.EngineBNoHold = true;
    if (shadow2d)
    {
        nds->GPU.SetShadow2D(2, false, false, 0);
        nds->GPU.Shadow2D->SelfCheck = true;
    }

    u32 romlen = (u32)rom.size();
    auto romdata = std::make_unique<u8[]>(romlen);
    memcpy(romdata.get(), rom.data(), romlen);
    rom.clear();
    rom.shrink_to_fit();

    NDSCart::NDSCartArgs cartargs {};
    if (!savpath.empty())
    {
        // a copy in memory; WriteNDSSave is a no-op, so the file is never written
        std::vector<u8> sav;
        if (!ReadFile(savpath, sav) || sav.empty())
        {
            fprintf(stderr, "can't read save %s\n", savpath.c_str());
            return 1;
        }
        cartargs.SRAM = std::make_unique<u8[]>(sav.size());
        memcpy(cartargs.SRAM.get(), sav.data(), sav.size());
        cartargs.SRAMLength = (u32)sav.size();
    }
    auto cart = NDSCart::ParseROM(std::move(romdata), romlen, nullptr, std::move(cartargs));
    if (!cart)
    {
        fprintf(stderr, "failed to parse ROM\n");
        return 1;
    }

    nds->SetNDSCart(std::move(cart));
    nds->Reset();
    nds->RTC.SetDateTime(rtc[0], rtc[1], rtc[2], rtc[3], rtc[4], rtc[5]);
    std::string romname = std::filesystem::path(rompath).filename().string();
    nds->SetupDirectBoot(romname);

    FILE* scfglog = nullptr;
    if (dsimode)
    {
        DSi& dsi = *(DSi*)nds.get();
        const NDSHeader& header = nds->NDSCartSlot.GetCart()->GetHeader();
        scfglog = fopen((outdir + "/scfg.tsv").c_str(), "w");
        if (scfglog)
        {
            fprintf(scfglog, "# cart unit code %02X (%s cart), game runs in %s mode after direct boot\n",
                header.UnitCode, (header.UnitCode & 0x02) ? "DSi-enhanced/DSi" : "DS-only",
                ConsoleModeName(dsi.SCFG_BIOS));
            fprintf(scfglog, "frame\tstate\n0\t%s\n", SCFGState(dsi).c_str());
            fflush(scfglog);
        }
        printf("cart unit code %02X, after direct boot: %s\n", header.UnitCode, SCFGState(dsi).c_str());
    }

    if (!statepath.empty())
    {
        // a copy of the bytes, as in WideCheck.cpp: Savestate only reads
        std::vector<u8> state;
        if (!ReadFile(statepath, state))
        {
            fprintf(stderr, "can't read %s\n", statepath.c_str());
            return 1;
        }
        Savestate st(state.data(), (u32)state.size(), false);
        if (st.Error || !nds->DoSavestate(&st) || st.Error)
        {
            fprintf(stderr, "can't load savestate %s\n", statepath.c_str());
            return 1;
        }
    }

    FILE* shadowLog = nullptr;
    Shadow2DReplay replay;
    if (shadow2d)
    {
        shadowLog = fopen((outdir + "/shadow2d.log").c_str(), "w");
        replay.Log = shadowLog;
        // Needs the blocks, so only with --accel; not with --threaded2d, as line 192 can come before the 2D thread drew the last lines.
        if (accel && !threaded2d)
        {
            nds->GPU.Shadow2D->FrameHook = Shadow2DReplay::Frame;
            nds->GPU.Shadow2D->FrameHookUser = &replay;
        }
    }
    if (hash2d)
    {
        Hash2DLog = fopen((outdir + "/hash2d.log").c_str(), "w");
        nds->GPU.Hash2DLogging = true;
    }
    if (hash3d)
    {
        Hash3DLog = fopen((outdir + "/hash3d.log").c_str(), "w");
        nds->GPU.Hash3DLogging = true;
    }
    if (scenestats)
        nds->GPU.SceneStats = 1;
    if (threaded2d)
        nds->GPU.SetThreaded2D(true);

    if (stats2d)
    {
        StatsLog = fopen((outdir + "/stats2d.log").c_str(), "w");
        nds->GPU.Set2DStatsLogging(true);
        nds->GPU.Stats2D->LogFrames = stats2d;
    }

    // main RAM only, written straight into the array like the direct boot does
    for (auto& poke : pokes)
        *(u32*)&nds->MainRAM[poke.first & nds->MainRAMMask] = poke.second;

    if (swilog && !SWILog::Open(outdir, blobmax, blobtotal))
    {
        fprintf(stderr, "can't open log files in %s\n", outdir.c_str());
        return 1;
    }

    FILE* framelog = fopen((outdir + "/frames.tsv").c_str(), "w");
    if (framelog) fprintf(framelog, "frame\ttop_white\tbottom_white\ttop_colors\tbottom_colors\tswi9\tswi7\tfile\n");

    FILE* emufile = nullptr;
    if (emulog)
    {
        emufile = fopen((outdir + "/emu.tsv").c_str(), "w");
        if (!emufile)
        {
            fprintf(stderr, "can't write %s/emu.tsv\n", outdir.c_str());
            return 1;
        }
        fprintf(emufile, "frame\tscene\tarm9\tarm7\tgeometry\tgxstat\tfifo\tstate\n");
    }

    nds->Start();

    u32 emulated = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (u32 frame = 0; frame < frames && !StopRequested; frame++)
    {
        SWILog::SetFrame(frame);
        CurFrame = frame;

        u32 keymask = 0xFFF;
        for (const Tap& tap : taps)
            if (frame >= tap.Frame && frame < tap.Frame + tap.Length)
                keymask &= ~(1 << tap.Key);
        nds->SetKeyMask(keymask);

        const Touch* touch = nullptr;
        for (const Touch& t : touches)
            if (frame >= t.Frame && frame < t.Frame + t.Length)
                touch = &t;
        if (touch)
            nds->TouchScreen(touch->X, touch->Y);
        else if (!touches.empty())
            nds->ReleaseScreen();

        nds->RunFrame();
        emulated++;

        if (emufile)
        {
            // only emulated state: two builds have to write the same bytes
            const GPU3D& gpu3d = nds->GPU.GPU3D;
            fprintf(emufile, "%u\t%016llx\t%llu\t%llu\t%llu\t%08X\t%u\t", frame + 1, (unsigned long long)gpu3d.HashRenderScene(),
                (unsigned long long)nds->ARM9Timestamp, (unsigned long long)nds->ARM7Timestamp,
                (unsigned long long)gpu3d.Timestamp, gpu3d.GXStat, gpu3d.CmdFIFO.Level());
            if (((frame + 1) % emulog) == 0 || frame + 1 == frames)
            {
                Savestate st;
                if (st.Error || !nds->DoSavestate(&st) || st.Error)
                {
                    fprintf(stderr, "can't save a state at frame %u\n", frame + 1);
                    return 1;
                }
                fprintf(emufile, "%016llx\n", (unsigned long long)XXH64(st.Buffer(), st.Length(), 0));
            }
            else
                fprintf(emufile, "-\n");
        }

        if (shadowLog && ((frame + 1) % shadow2d) == 0)
        {
            // What the recorder would let the compositor draw, counted at line 192 of each frame.
            Shadow2DRecorder& rec = *nds->GPU.Shadow2D;
            u32 total = 0;
            for (u32 count : rec.ReasonCounts) total += count;
            fprintf(shadowLog, "SHADOW2D frame=%u lines=%u eligible=%u blockerrors=%u instances=%llu cpu=",
                frame + 1, total, rec.ReasonCounts[Shadow2D::R_None], rec.SelfCheckErrors, (unsigned long long)rec.CountedInstances);
            bool first = true;
            for (u32 i = 1; i < Shadow2D::R_Count; i++)
            {
                if (!rec.ReasonCounts[i]) continue;
                fprintf(shadowLog, "%s%s:%u", first ? "" : ",", Shadow2D::ReasonName(i), rec.ReasonCounts[i]);
                first = false;
            }
            fprintf(shadowLog, "%s replaylines=%llu replaymismatches=%llu stalemem=%llu winlines=%llu objwinon=%llu objwinlines=%llu"
                " affinelines=%llu extlines=%llu hireslines=%llu affineruns=%llu perlineruns=%llu stackmismatches=%llu subpixels=%llu subdiffers=%llu\n",
                first ? "-" : "", (unsigned long long)replay.Lines, (unsigned long long)replay.Mismatches,
                (unsigned long long)replay.MemMismatches, (unsigned long long)replay.WindowLines,
                (unsigned long long)replay.ObjWindowOnLines, (unsigned long long)replay.ObjWindowLines,
                (unsigned long long)replay.AffineLines, (unsigned long long)replay.ExtLines,
                (unsigned long long)replay.HiresLines, (unsigned long long)replay.AffineRuns, (unsigned long long)replay.PerLineRuns, (unsigned long long)replay.StackMismatches,
                (unsigned long long)replay.SubPixels, (unsigned long long)replay.SubDiffers);
            replay.Lines = replay.Mismatches = replay.MemMismatches = replay.WindowLines = 0;
            replay.ObjWindowOnLines = replay.ObjWindowLines = 0;
            replay.AffineLines = replay.ExtLines = replay.HiresLines = replay.AffineRuns = replay.PerLineRuns = replay.StackMismatches = 0;
            replay.SubPixels = replay.SubDiffers = 0;
            fflush(shadowLog);
            for (u32& count : rec.ReasonCounts) count = 0;
            rec.SelfCheckErrors = 0;
            rec.CountedInstances = 0;
        }

        bool last = (frame + 1 == frames);
        if (last || (shotevery && ((frame + 1) % shotevery) == 0))
        {
            char name[64];
            snprintf(name, sizeof(name), "frame_%05u.bmp", frame + 1);
            ScreenStats stats = WriteScreenshot(*nds, outdir + "/" + name);
            if (framelog)
            {
                fprintf(framelog, "%u\t%.3f\t%.3f\t%u\t%u\t%llu\t%llu\t%s\n", frame + 1,
                    stats.White[0], stats.White[1], stats.Colors[0], stats.Colors[1],
                    (unsigned long long)SWILog::GetCallCount(0), (unsigned long long)SWILog::GetCallCount(1), name);
                fflush(framelog);
            }
            if (scfglog)
            {
                fprintf(scfglog, "%u\t%s\n", frame + 1, SCFGState(*(DSi*)nds.get()).c_str());
                fflush(scfglog);
            }
            printf("frame %u: top white %.0f%% (%u colors), bottom white %.0f%% (%u colors), SWIs ARM9 %llu ARM7 %llu\n",
                frame + 1, stats.White[0] * 100, stats.Colors[0], stats.White[1] * 100, stats.Colors[1],
                (unsigned long long)SWILog::GetCallCount(0), (unsigned long long)SWILog::GetCallCount(1));
            fflush(stdout);
        }
    }
    double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    printf("ran %u frames in %.1f s\n", frames, secs);

    SWILog::Close(&nds->ARM9, &nds->ARM7);
    if (dumpmainram)
    {
        FILE* f = fopen((outdir + "/mainram.bin").c_str(), "wb");
        if (f)
        {
            fwrite(nds->MainRAM, 1, nds->MainRAMMask + 1, f);
            fclose(f);
        }
    }
    if (dumplen)
    {
        FILE* f = fopen((outdir + "/range.bin").c_str(), "wb");
        if (f)
        {
            for (u32 i = 0; i < dumplen; i++)
                fputc(nds->MainRAM[(dumpaddr + i) & nds->MainRAMMask], f);
            fclose(f);
        }
    }
    if (emufile && (fflush(emufile) != 0 || ferror(emufile) || fclose(emufile) != 0))
    {
        fprintf(stderr, "can't write %s/emu.tsv\n", outdir.c_str());
        return 1;
    }
    if (emulog && emulated < frames)
    {
        // two short logs could compare equal
        fprintf(stderr, "emu.tsv is short, the emulator stopped after %u of %u frames\n", emulated, frames);
        return 1;
    }
    if (framelog) fclose(framelog);
    if (scfglog) fclose(scfglog);
    if (StatsLog) fclose(StatsLog);
    StatsLog = nullptr;
    if (shadowLog) fclose(shadowLog);
    nds->Stop();
    if (Hash2DLog) fclose(Hash2DLog);
    Hash2DLog = nullptr;
    if (Hash3DLog) fclose(Hash3DLog);
    Hash3DLog = nullptr;
    if (CoreLog) fclose(CoreLog);
    return 0;
}
