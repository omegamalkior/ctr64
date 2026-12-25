/* ctr64 as a RetroArch 3DS core (built with CTR64_RA, CMake option CTR64_RETROARCH_CORE).
 *
 * RetroArch is the frontend: it owns the screens, the menu, input, audio output and save states.
 * The core is the same Mupen64Plus-Next + GLideN64-on-PICA200 as the ctr64 app. This file stands
 * in for the app's frontend pieces (main.c, core_host.c, video.c, prof.c):
 *
 *  - video: GLideN64 renders with ctr64's PICA backend as in the app; where the app presents the
 *    window texture on the top screen, the transfer engine converts it into a linear RGB565 image
 *    (in GPU-visible memory, so RetroArch's ctr driver copies it to its texture with the GPU)
 *    which retro_run hands to RetroArch.
 *  - the GPU: RetroArch draws with libctru's command buffer globals and submits transfers itself.
 *    The core's command buffer state is swapped in for retro_run and out again afterwards, and the
 *    frame is finished on the GPU before RetroArch gets it. GLideN64 runs on its own thread as
 *    in the app; it is parked at a GPU gate while RetroArch has the GPU (see the gates below).
 *  - audio: the game's samples at its own rate, resampled (linear) to 44.1 kHz for RetroArch.
 *  - ROMs: read here (need_fullpath) into a buffer the core adopts; ROMs over 16 MB on an Old 3DS
 *    are streamed from the SD card (rom_stream.c), as in the app.
 */
#include <3ds.h>
#include <malloc.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include "libretro.h"

#include "ctru_abi.h"
#include "debug_crumb.h"
#include "pica/pica.h"
#include "rom_stream.h"
#include "settings.h"
#include "video.h"

#define DATA_DIR "sdmc:/3ds/ctr64"

/* ---- symbols the core expects from the ctr64 app ------------------------------------------ */
unsigned long long ctr64_alist_ticks[32];
unsigned long long ctr64_prof_audio_wait_ticks;
int ctr64_prof_on;
int ctr64_profiler;
const char *volatile ctr64_crumb;
extern const char *volatile ctr64_gcrumb;
unsigned long long ctr64_ticks(void) { return svcGetSystemTick(); }
int ctr64_aa_ready(void) { return 0; } /* no anti-aliasing reserve (RetroArch owns the memory) */
void *ctr64_xlinear_alloc(u32 size, u32 align) { (void)size; (void)align; return NULL; }
bool ctr64_xlinear_free(void *p) { (void)p; return false; }
u32 ctr64_xlinear_free_bytes(void) { return 0; }
/* the standard (buffered) save state format is used with RetroArch: never called */
void ctr64_state_fill(void *dst, size_t bytes) { (void)dst; (void)bytes; }
void ctr64_state_put(const void *src, size_t bytes) { (void)src; (void)bytes; }
bool prof_shot_ready(void) { return false; }
void prof_shot(unsigned vi, const u8 *rgba, unsigned pitch) { (void)vi; (void)rgba; (void)pitch; }

static unsigned g_runs, g_frames_out;
static u64 g_stat_t0, g_run_t0, g_run_ticks;
static unsigned g_stat_runs, g_stat_frames, g_stat_sec;
static FILE *g_stats;
static u64 g_wait_ticks;
static FILE *g_log;
void ctr64_log_line(const char *line)
{
    if (!g_log) {
        mkdir("sdmc:/3ds", 0777);
        mkdir(DATA_DIR, 0777);
        g_log = fopen(DATA_DIR "/retroarch.log", "w");
    }
    if (g_log) {
        fputs(line, g_log);
        if (!*line || line[strlen(line) - 1] != '\n')
            fputc('\n', g_log);
        fflush(g_log);
    }
}
static void logf_(const char *fmt, ...)
{
    char buf[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof(buf), fmt, ap);
    va_end(ap);
    ctr64_log_line(buf);
}

/* ---- GPU state shared with RetroArch ------------------------------------------------------- */
/* RetroArch's ctr video driver finishes its GPU work at the end of each frame when this is set
 * (gfx/drivers/ctr_gfx.c in the ctr64 RetroArch build): libctru's GX queue counts GSP interrupts,
 * so the core's and RetroArch's GPU work must not overlap */
bool ctr_core_gpu_exclusive = true;

extern u32 *gpuCmdBuf;
extern u32 gpuCmdBufSize, gpuCmdBufOffset;
typedef struct { u32 *buf, size, off; } CmdState;
static CmdState g_ra_cmd, g_core_cmd;
static void cmd_save(CmdState *s) { s->buf = gpuCmdBuf; s->size = gpuCmdBufSize; s->off = gpuCmdBufOffset; }
static void cmd_load(const CmdState *s) { gpuCmdBuf = s->buf; gpuCmdBufSize = s->size; gpuCmdBufOffset = s->off; }
void pica_ra_bind(bool on); /* pica.c: binds/unbinds ctr64's GX command queue */
void pica_untile_rgb565_async(const void *src, u16 width, u16 rows, void *dst); /* pica.c */

static void gpu_enter(void)
{
    cmd_save(&g_ra_cmd);
    cmd_load(&g_core_cmd);
    pica_ra_bind(true);
}
static void gpu_leave(void)
{
    cmd_save(&g_core_cmd);
    cmd_load(&g_ra_cmd);
    pica_ra_bind(false);
}

/* ---- the graphics thread and RetroArch's use of the GPU ------------------------------------ */
/* GLideN64 runs on its own thread as in the app (gfx_async.c) and keeps working on a display
 * list across retro_run calls. RetroArch uses the GPU between them, so the thread does its GPU
 * work inside gates (CTR64_GPU_SCOPE in gfx/pica_ContextImpl.cpp):
 *  - at the end of retro_run the emulation thread asks for a park and waits until the graphics
 *    thread is outside a gate (at most one draw or upload away). It then closes the PICA frame
 *    in progress (pica_ra_park), waits for the GPU and hands the GPU to RetroArch;
 *  - a parked graphics thread goes on with CPU-only work (vertices, clipping) and stops at its
 *    next gate until the next retro_run begins. Its first GPU call then starts a new PICA frame,
 *    which sets all GPU state again. */
extern void *ctr64_gfx_worker_tls; /* gfx_async.c */
void pica_ra_park(void);           /* pica.c */
/* Waits re-check every 0.25 ms: a wakeup between cores can get lost (gfx_async.c WAKE_RECHECK_NS);
 * a lost one here hung about 1 run in 5 on the New 3DS (2026-12-05) */
#define GATE_RECHECK_NS 250000LL
static LightLock g_gate_lock;
static CondVar g_gate_cv;
static unsigned g_gate_signals, g_gate_lost; /* broadcasts; timeouts that slept through one */
static void gate_wait(void)
{
    const unsigned sig = g_gate_signals;
    if (CondVar_WaitTimeout(&g_gate_cv, &g_gate_lock, GATE_RECHECK_NS) != 0 && g_gate_signals != sig)
        g_gate_lost++;
}
static bool g_gate_init, g_park_req = true; /* parked until the first retro_run */
static volatile bool g_gate_inside;
static int g_gate_depth;          /* graphics thread only */
static bool g_gpu_owned;          /* emulation thread: between gpu_enter and gpu_leave */
static unsigned g_gate_parks, g_gate_ungated;
static u64 g_gate_wait_ticks;
static int g_parktest;            /* dev aid parktest.txt: the graphics thread ends the PICA frame every N gates */

static void gate_setup(void)
{
    if (!g_gate_init) {
        LightLock_Init(&g_gate_lock);
        CondVar_Init(&g_gate_cv);
        g_gate_init = true;
    }
}

void ctr64_gpu_gate_enter(void)
{
    if (!ctr64_gfx_worker_tls || getThreadLocalStorage() != ctr64_gfx_worker_tls)
        return; /* the emulation thread: inside retro_run, the GPU is the core's */
    if (g_gate_depth++ > 0)
        return;
    LightLock_Lock(&g_gate_lock);
    if (g_park_req) {
        const u64 t0 = svcGetSystemTick();
        g_gate_parks++;
        while (g_park_req)
            gate_wait();
        g_gate_wait_ticks += svcGetSystemTick() - t0;
    }
    g_gate_inside = true;
    LightLock_Unlock(&g_gate_lock);
    if (g_parktest > 0) {
        static int n;
        if (++n >= g_parktest) {
            n = 0;
            pica_ra_park();
        }
    }
}

void ctr64_gpu_gate_leave(void)
{
    if (!ctr64_gfx_worker_tls || getThreadLocalStorage() != ctr64_gfx_worker_tls)
        return;
    if (--g_gate_depth > 0)
        return;
    LightLock_Lock(&g_gate_lock);
    g_gate_inside = false;
    if (g_park_req)
        { g_gate_signals++; CondVar_Broadcast(&g_gate_cv); }
    LightLock_Unlock(&g_gate_lock);
}

/* development check: GPU work of the graphics thread outside a gate */
void ctr64_gpu_gate_check(const char *where)
{
    if (ctr64_gfx_worker_tls && getThreadLocalStorage() == ctr64_gfx_worker_tls && g_gate_depth == 0 &&
        g_gate_ungated++ < 5)
        logf_("UNGATED GPU use: %s (%s)", where, ctr64_crumb ? ctr64_crumb : "?");
}

/* the core takes the GPU (retro_run and the other entry points that run the emulator) */
static void gpu_scope_begin(void)
{
    gate_setup();
    if (g_gpu_owned)
        return;
    gpu_enter();
    g_gpu_owned = true;
    LightLock_Lock(&g_gate_lock);
    g_park_req = false;
    { g_gate_signals++; CondVar_Broadcast(&g_gate_cv); }
    LightLock_Unlock(&g_gate_lock);
}

/* ... and gives it back with nothing of its own in flight */
static void gpu_scope_end(void)
{
    if (!g_gpu_owned)
        return;
    LightLock_Lock(&g_gate_lock);
    g_park_req = true;
    while (g_gate_inside)
        gate_wait();
    LightLock_Unlock(&g_gate_lock);
    pica_ra_park();
    pica_wait_idle();
    gpu_leave();
    g_gpu_owned = false;
}

/* libretro.c: around save states, reset and unloading, which run the emulator outside retro_run */
void ctr64_ra_gpu_begin(void) { gpu_scope_begin(); }
void ctr64_ra_gpu_end(void) { gpu_scope_end(); }

/* ---- core options the 3DS needs (the ctr64 app's k_overrides, core_host.c) -------------- */
static const struct { const char *key, *value; } k_forced[] = {
    {"mupen64plus-cpucore", "dynamic_recompiler"},
    {"mupen64plus-rsp-plugin", "hle"},
    {"mupen64plus-rdp-plugin", "gliden64"},
    {"mupen64plus-ThreadedRenderer", "False"},
    {"mupen64plus-EnableFBEmulation", "True"},
    {"mupen64plus-EnableNativeResFactor", "1"},
    {"mupen64plus-MultiSampling", "0"},
    {"mupen64plus-FXAA", "0"},
    {"mupen64plus-EnableCopyColorToRDRAM", "Off"},
    {"mupen64plus-EnableCopyDepthToRDRAM", "Off"},
    {"mupen64plus-EnableCopyAuxToRDRAM", "False"},
    {"mupen64plus-EnableN64DepthCompare", "False"},
    {"mupen64plus-EnableShadersStorage", "False"},
    {"mupen64plus-EnableLODEmulation", "False"},
    {"mupen64plus-EnableHWLighting", "False"},
    {"mupen64plus-EnableLegacyBlending", "True"},
    {"mupen64plus-EnableFragmentDepthWrite", "False"},
    {"mupen64plus-EnableInaccurateTextureCoordinates", "True"},
    {"mupen64plus-EnableOverscan", "Disabled"},
    {"mupen64plus-txHiresEnable", "False"},
    {"mupen64plus-txFilterMode", "None"},
    {"mupen64plus-txEnhancementMode", "None"},
    {"mupen64plus-aspect", "4:3"},
    {"mupen64plus-43screensize", "320x240"},
    {"mupen64plus-MaxTxCacheSize", "600"},
};

const char *ctr64_ra_forced_option(const char *key)
{
    for (size_t i = 0; i < sizeof(k_forced) / sizeof(k_forced[0]); i++)
        if (!strcmp(key, k_forced[i].key))
            return k_forced[i].value;
    return NULL;
}

/* ---- video -------------------------------------------------------------------------------- */
static bool g_video_ready;

static struct {
    const void *tex;
    u16 tw, th, w, h;
} g_src;
static u16 *g_out[2];
static u32 g_out_bytes;
static int g_out_cur;
static bool g_frame_ready;
static unsigned g_presents, g_dump_from;
static unsigned g_dump_every; /* ra_dump.txt "N M": every M-th image from N */
static u64 g_frame_fence;
static const void *g_frame;
static unsigned g_fw = 320, g_fh = 240;
static size_t g_fpitch = 640;

void video_draw_fullscreen(const void *tex, u16 tw, u16 th, GPU_TEXCOLOR fmt, u16 w, u16 h, bool top_is_t0,
                           bool linear)
{
    (void)fmt; (void)top_is_t0; (void)linear;
    g_src.tex = tex;
    g_src.tw = tw;
    g_src.th = th;
    g_src.w = w;
    g_src.h = h;
}

void video_present(void)
{
    if (g_src.tex) {
        const u32 bytes = (u32)g_src.tw * g_src.th * 2;
        if (bytes > g_out_bytes) {
            for (int i = 0; i < 2; i++) {
                if (g_out[i])
                    linearFree(g_out[i]);
                g_out[i] = linearMemAlign(bytes, 128);
            }
            g_out_bytes = (g_out[0] && g_out[1]) ? bytes : 0;
        }
        if (g_out_bytes) {
            g_out_cur ^= 1;
            u16 *dst = g_out[g_out_cur];
            ctr64_gcrumb = "ra: untile";
            pica_untile_rgb565_async(g_src.tex, g_src.tw, g_src.th, dst);
            g_frame_fence = pica_fence();
            /* untiled (no flip), the image's top row is row th - h, rows going down */
            g_frame = dst + (size_t)(g_src.th - g_src.h) * g_src.tw;
            g_fw = g_src.w;
            g_fh = g_src.h;
            g_fpitch = (size_t)g_src.tw * 2;
            g_frame_ready = true;
            g_presents++;
            if (g_dump_from && g_presents >= g_dump_from &&
                (g_dump_every ? (g_presents - g_dump_from) % g_dump_every == 0 : g_presents < g_dump_from + 4)) {
                /* dev aid ra_dump.txt (a number N): images N..N+3 as ra_dump_<n>.raw (RGB565);
                 * "N M": image N and every M-th after it */
                char name[64];
                pica_wait_fence(g_frame_fence);
                pica_cache_invalidate(dst, g_out_bytes);
                snprintf(name, sizeof(name), DATA_DIR "/ra_dump_%u.raw", g_presents);
                FILE *o = fopen(name, "wb");
                if (o) {
                    for (unsigned y = 0; y < g_fh; y++)
                        fwrite((const u8 *)g_frame + y * g_fpitch, 2, g_fw, o);
                    fclose(o);
                }
            }
        }
        g_src.tex = NULL;
    }
    ctr64_gcrumb = "ra: frame_end";
    pica_frame_end(NULL, GFX_TOP);
    ctr64_gcrumb = "ra: presented";
}

void ctr64_ra_geometry(struct retro_game_geometry *g)
{
    g->base_width = 320;
    g->base_height = 240;
    g->max_width = 320; /* the image is GLideN64's 320x240 window whatever the game's resolution */
    g->max_height = 240;
    g->aspect_ratio = 4.0f / 3.0f;
}

static bool video_start(void)
{
    if (g_video_ready)
        return true;
    cmd_save(&g_ra_cmd);
    logf_("before pica_init: linear free %u KB, vram free %u KB", (unsigned)linearSpaceFree() / 1024,
          (unsigned)vramSpaceFree() / 1024);
    /* video.c as in the app: pica_init, the shaders, the GPU fill and non-power-of-two texture
     * self-tests (nothing is presented: pica_frame_end leaves the screens to RetroArch) */
    extern bool video_init(void);
    if (!video_init()) {
        logf_("video_init failed");
        cmd_load(&g_ra_cmd);
        return false;
    }
    pica_wait_idle();
    cmd_save(&g_core_cmd);
    cmd_load(&g_ra_cmd);
    pica_ra_bind(false);
    g_video_ready = true;
    extern char pica_fill_report[96];
    extern char video_npot_report[96];
    logf_("%s", pica_fill_report);
    logf_("%s", video_npot_report);
    return true;
}

/* ---- ROM ------------------------------------------------------------------------------------ */
static bool dev_file_early(const char *name)
{
    char path[64];
    snprintf(path, sizeof(path), DATA_DIR "/%s", name);
    FILE *f = fopen(path, "r");
    if (f)
        fclose(f);
    return f != NULL;
}

void *ctr64_ra_load_rom(const char *path, size_t *size_out)
{
    settings_defaults(&g_settings);
    /* GLideN64 on its own thread, as in the app (parked while RetroArch uses the GPU, see the
     * gates above). Dev switch nothread.txt: on the emulation thread instead. */
    g_settings.threaded_video = !dev_file_early("nothread.txt");
    {
        extern volatile bool ctr64_speed_behind; /* frameskip.c: no speed limiter here, so a display
                                                  * list's RDP is "done" when the thread is (gfx_async.c) */
        ctr64_speed_behind = true;
    }
    g_settings.threaded_audio = false;
    g_settings.frameskip = 0;          /* RetroArch has its own frame skipping */
    g_settings.speed_limit = false;    /* RetroArch paces the frames */
    g_settings.remember_blocks = false;
    g_settings.aspect = ASPECT_STRETCH; /* the window is the 4:3 image itself (pica_DisplayWindow) */
    g_settings.anti_aliasing = false;
    settings_publish();

    if (!video_start())
        return NULL;
    FILE *f = path ? fopen(path, "rb") : NULL;
    if (!f) {
        logf_("cannot open %s", path ? path : "(no path)");
        return NULL;
    }
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    if (size < 0x1000 || size > 0xFC00000) {
        fclose(f);
        logf_("%s: not an N64 ROM (%ld bytes)", path, size);
        return NULL;
    }
    mkdir("sdmc:/3ds", 0777);
    mkdir(DATA_DIR, 0777);
    bool stream = rom_stream_wanted(size, DATA_DIR);
    void *data = stream ? NULL : malloc(size);
    if (!stream && !data)
        stream = true;
    if (stream) {
        data = (void *)rom_stream_open(f, size, DATA_DIR, NULL); /* takes f */
        logf_("ROM streamed from the SD card: %s", data ? "ok" : "FAILED");
    } else if (fread(data, 1, size, f) != (size_t)size) {
        fclose(f);
        free(data);
        logf_("%s: read error", path);
        return NULL;
    } else {
        fclose(f);
    }
    *size_out = (size_t)size;
    struct mallinfo mi = mallinfo();
    logf_("ROM %s: %ld KB, heap used %u KB, linear free %u KB, vram free %u KB", path, size / 1024,
          mi.uordblks / 1024, (unsigned)linearSpaceFree() / 1024, (unsigned)vramSpaceFree() / 1024);
    return data;
}

extern retro_hw_context_reset_t ctr64_core_context_reset; /* core_compat/glsm_ctr.c */

extern void *volatile ctr64_gret[2];
/* stall watchdog (development aid): logs ctr64's breadcrumb when retro_run stops returning */
static volatile unsigned g_runs_seen;
static volatile bool g_in_run;
static void watchdog(void *arg)
{
    (void)arg;
    unsigned last = ~0u, stuck = 0;
    while (1) {
        svcSleepThread(1000000000LL);
        if (g_runs_seen == last && g_in_run) {
            if (++stuck <= 3)
                logf_("stall %us in run %u at: %s | worker: %s ret %p %p | park_req %d inside %d depth %d owned %d",
                      stuck, last, ctr64_crumb ? ctr64_crumb : "?", ctr64_gcrumb ? ctr64_gcrumb : "?", ctr64_gret[0],
                      ctr64_gret[1], g_park_req, g_gate_inside, g_gate_depth, g_gpu_owned);
        } else
            stuck = 0;
        last = g_runs_seen;
    }
}

static bool dev_file(const char *name)
{
    char path[64];
    snprintf(path, sizeof(path), DATA_DIR "/%s", name);
    FILE *f = fopen(path, "r");
    if (f)
        fclose(f);
    return f != NULL;
}

static bool g_stats_on, g_dump_on, g_statetest;

bool ctr64_ra_after_load(void)
{
    /* the core starts the emulator (and GLideN64) in its context reset */
    gpu_scope_begin();
    if (ctr64_core_context_reset)
        ctr64_core_context_reset();
    gpu_scope_end();
    logf_("loaded: linear free %u KB, vram free %u KB", (unsigned)linearSpaceFree() / 1024,
          (unsigned)vramSpaceFree() / 1024);
    g_stats_on = dev_file("stats.txt");  /* stats.log: one line a second */
    {   /* parktest.txt (a number N): the graphics thread closes the PICA frame every N gates */
        FILE *pt = fopen(DATA_DIR "/parktest.txt", "r");
        if (pt) {
            if (fscanf(pt, "%d", &g_parktest) != 1)
                g_parktest = 0;
            fclose(pt);
        }
    }
    g_dump_on = dev_file("ra_dump.txt"); /* ra_dump.raw: one RGB565 image after run 200 */
    g_statetest = dev_file("statetest.txt");
    if (g_dump_on) {
        FILE *df = fopen(DATA_DIR "/ra_dump.txt", "r");
        if (df) {
            if (fscanf(df, "%u %u", &g_dump_from, &g_dump_every) < 1 || g_dump_from < 2)
                g_dump_from = 0;
            fclose(df);
        }
    }
    if (dev_file("watchdog.txt")) {
        s32 prio = 0x30;
        svcGetThreadPriority(&prio, CUR_THREAD_HANDLE);
        threadCreate(watchdog, NULL, 8192, prio - 2, -2, true);
    }
    return true;
}

/* ---- each frame ------------------------------------------------------------------------------- */
void ctr64_ra_run_begin(void)
{
    g_run_t0 = svcGetSystemTick();
    g_in_run = true;
    gpu_scope_begin();
}

static bool g_stat_new_frame;
static void stats_tick(void)
{
    /* "t <s> fps <retro_runs/s> emu <ms per retro_run> images <new images/s>" */
    const u64 now = svcGetSystemTick();
    g_run_ticks += now - g_run_t0;
    g_stat_runs++;
    g_stat_frames += g_stat_new_frame;
    if (!g_stat_t0) {
        g_stat_t0 = now;
        return;
    }
    if (now - g_stat_t0 < SYSCLOCK_ARM11)
        return;
    const double wall = (double)(now - g_stat_t0) / SYSCLOCK_ARM11;
    if (!g_stats)
        g_stats = fopen(DATA_DIR "/stats.log", "w");
    if (g_stats) {
        fprintf(g_stats, "t %u fps %.1f emu %.2f images %.1f gpuwait %.2f parks %u parked %.2f\n", ++g_stat_sec,
                g_stat_runs / wall, (double)g_run_ticks * 1000.0 / SYSCLOCK_ARM11 / g_stat_runs, g_stat_frames / wall,
                (double)g_wait_ticks * 1000.0 / SYSCLOCK_ARM11 / g_stat_runs, g_gate_parks,
                (double)g_gate_wait_ticks * 1000.0 / SYSCLOCK_ARM11 / g_stat_runs);
        extern unsigned pica_queue_idle_polls; /* pica.c */
        if (pica_queue_idle_polls)
            fprintf(g_stats, "  pica: %u queue-idle polls so far\n", pica_queue_idle_polls);
        if (g_gate_lost)
            fprintf(g_stats, "  gate: %u lost wakeups so far\n", g_gate_lost);
        static unsigned dumps;
        if (g_stat_sec == 20 || (g_stat_frames == 0 && g_stat_sec > 10 && dumps++ < 3)) { /* t 20: a healthy baseline */
            /* images stopped: what the game waits for (main.c does the same in its stall report) */
            extern unsigned int ctr64_sp_tasks[3], ctr64_gfx_dp_forced;
            extern void ctr64_rsp_debug(FILE *f), ctr64_audio_debug(FILE *f);
            fprintf(g_stats, "  no image: rsp tasks gfx %u audio %u other %u, dp forced %u | main %s | worker %s\n",
                    ctr64_sp_tasks[0], ctr64_sp_tasks[1], ctr64_sp_tasks[2], ctr64_gfx_dp_forced,
                    ctr64_crumb ? ctr64_crumb : "?", ctr64_gcrumb ? ctr64_gcrumb : "?");
            ctr64_rsp_debug(g_stats);
            ctr64_audio_debug(g_stats);
        }
        g_gate_parks = 0;
        g_gate_wait_ticks = 0;
        g_wait_ticks = 0;
        fflush(g_stats);
    }
    g_stat_t0 = now;
    g_stat_runs = g_stat_frames = 0;
    g_run_ticks = 0;
}

bool ctr64_ra_run_end(const void **frame, unsigned *w, unsigned *h, size_t *pitch)
{
    /* everything the core queued is done before RetroArch touches the GPU (it copies the frame
     * with the GPU right after; see ctr_core_gpu_exclusive) */
    (void)g_frame_fence;
    const u64 tw = svcGetSystemTick();
    if (!g_settings.threaded_video) {
        extern void ctr64_gfx_drain(void);
        ctr64_gfx_drain();
    }
    gpu_scope_end(); /* the graphics thread is parked, the GPU idle: the newest image is complete */
    g_wait_ticks += svcGetSystemTick() - tw;
    const bool frame_ready = g_frame_ready;
    g_frame_ready = false;
    g_runs++;
    g_runs_seen = g_runs;
    g_in_run = false;
    if (frame_ready)
        g_frames_out++;
    if (g_runs <= 3)
        logf_("run %u: %u images, %ux%u; linear free %u KB", g_runs, g_frames_out, g_fw, g_fh,
              (unsigned)linearSpaceFree() / 1024);
    g_stat_new_frame = frame_ready;
    if (g_stats_on)
        stats_tick();
    static bool dumped;
    if (g_dump_on && frame_ready && g_runs >= 200 && !dumped) {
        dumped = true;
        pica_cache_invalidate(g_out[g_out_cur], g_out_bytes);
        FILE *o = fopen(DATA_DIR "/ra_dump.raw", "wb");
        if (o) {
            for (unsigned y = 0; y < g_fh; y++)
                fwrite((const u8 *)g_frame + y * g_fpitch, 2, g_fw, o);
            fclose(o);
        }
    }
    if (g_statetest && (g_runs == 400 || g_runs == 700 || g_runs == 720)) {
        /* dev aid statetest.txt: save a state at run 400, load it at run 700, reset at run 720 */
        extern size_t retro_serialize_size(void);
        extern bool retro_serialize(void *data, size_t size);
        extern bool retro_unserialize(const void *data, size_t size);
        extern void retro_reset(void);
        static void *st;
        static size_t st_size;
        if (g_runs == 400) {
            st_size = retro_serialize_size();
            st = malloc(st_size);
            logf_("statetest: save %s", st && retro_serialize(st, st_size) ? "ok" : "FAILED");
        } else if (g_runs == 700) {
            logf_("statetest: load %s", st && retro_unserialize(st, st_size) ? "ok" : "FAILED");
        } else {
            retro_reset();
            logf_("statetest: reset");
        }
    }
    *w = g_fw;
    *h = g_fh;
    *pitch = g_fpitch;
    *frame = frame_ready ? g_frame : NULL;
    return frame_ready;
}

/* ---- audio: the game's rate -> 44.1 kHz (linear interpolation, 16.16 fixed point) ---------- */
extern retro_audio_sample_batch_t audio_batch_cb;
static int16_t g_aout[2048 * 2];
static uint32_t g_apos;            /* 16.16 position into the input, relative to g_aprev */
static int16_t g_aprev[2];         /* last input frame of the previous call */

void ctr64_audio_push(const int16_t *in, size_t count, unsigned rate)
{
    if (!audio_batch_cb || !count || !rate)
        return;
    const uint32_t step = (uint32_t)(((uint64_t)rate << 16) / 44100);
    size_t n = 0;
    /* sample k of the input: k = 0 is g_aprev, k >= 1 is in[k - 1] */
    while (1) {
        const uint32_t k = g_apos >> 16;
        if (k >= count)
            break;
        const uint32_t fr = g_apos & 0xFFFF;
        const int16_t *a = k == 0 ? g_aprev : &in[(k - 1) * 2];
        const int16_t *b = &in[k * 2];
        g_aout[n * 2] = (int16_t)(a[0] + (((int32_t)(b[0] - a[0]) * (int32_t)fr) >> 16));
        g_aout[n * 2 + 1] = (int16_t)(a[1] + (((int32_t)(b[1] - a[1]) * (int32_t)fr) >> 16));
        if (++n == 2048) {
            audio_batch_cb(g_aout, n);
            n = 0;
        }
        g_apos += step;
    }
    if (n)
        audio_batch_cb(g_aout, n);
    g_apos -= (uint32_t)count << 16;
    g_aprev[0] = in[(count - 1) * 2];
    g_aprev[1] = in[(count - 1) * 2 + 1];
}


/* ---- ctr64 0.9.4: what the standalone app's main.c, core_host.c, prof.c, vru.c and video.c
 * provide, for the core (those files are not part of it) ---------------------------------------- */
const char *volatile ctr64_gcrumb = "start"; /* the video worker's crumbs (main.c: crash reports) */
void *volatile ctr64_gret[2];
void ctr64_time_mark(const char *what) { (void)what; } /* main.c: timing.log */
/* prof.c: the profiler's file writer; false = not taken (the caller frees the data) */
bool prof_write_file(const char *path, void *data, unsigned size) { (void)path; (void)data; (void)size; return false; }
void prof_files_flush(unsigned ms) { (void)ms; }
/* main.c: VFP RunFast (flush-to-zero, default NaN, no traps) on each emulation thread */
void ctr64_vfp_runfast(int who)
{
    (void)who;
    u32 fpscr;
    __asm__ volatile("vmrs %0, fpscr" : "=r"(fpscr));
    fpscr |= (1u << 24) | (1u << 25);
    fpscr &= ~0x9F00u;
    __asm__ volatile("vmsr fpscr, %0" : : "r"(fpscr));
}
/* main.c: the extra memory reserve of the standalone app (none here) */
u32 ctr64_mem_reserve_left(void) { return 0; }
const char *ctr64_mem_reserve_state(void) { return "none (RetroArch core)"; }
bool ctr64_mem_grant_gpu(void) { return false; }
/* core_host.c: the ROM id (header CRC1, CRC2, country), the same text as the app's */
const char *core_host_rom_id(void)
{
    extern unsigned char ROM_HEADER[]; /* mupen64plus-core main/rom.c (m64p_rom_header, big-endian bytes) */
    static char id[24];
    const unsigned char *h = ROM_HEADER;
    snprintf(id, sizeof(id), "%02X%02X%02X%02X%02X%02X%02X%02X-%02X", h[0x10], h[0x11], h[0x12], h[0x13], h[0x14],
             h[0x15], h[0x16], h[0x17], h[0x3E]);
    return id;
}
/* vru.c: the Voice Recognition Unit (not in the core: no VRU plugged in) */
int ctr64_vru_port = -1;
void ctr64_vru_clear_words(uint8_t length) { (void)length; }
void ctr64_vru_send_word(uint16_t length, uint16_t *word, uint8_t lang) { (void)length; (void)word; (void)lang; }
void ctr64_vru_set_mic(int state) { (void)state; }
void ctr64_vru_read_results(uint16_t *error_flags, uint16_t *num_results, uint16_t *mic_level, uint16_t *voice_level,
                            uint16_t *voice_length, uint16_t *matches)
{
    *error_flags = 0x0400; /* "voice too low", as vru.c with nothing said */
    *num_results = *mic_level = *voice_level = *voice_length = 0;
    for (int i = 0; i < 10; i++)
        matches[i] = (i & 1) ? 0 : 0x7FFF;
}
/* video.c: the app's screen drawing (the core's image goes to RetroArch; m_winRot is off) */
void video_draw_borders(const PicaTarget *t) { (void)t; }
void video_draw_scanlines(const PicaTarget *t, int level) { (void)t; (void)level; }
void video_present_target(const PicaTarget *t) { (void)t; }

/* 0.9.6 / 0.9.7-dev main.c & core_host.c stand-ins for RetroArch core */
uint32_t ctr64_app_mem_size(void) { return osGetMemRegionSize(MEMREGION_APPLICATION); }
bool ctr64_sim_o3ds(void) { return false; }
volatile unsigned ctr64_dump_count = 0;
void core_host_flush_log(void) {}
