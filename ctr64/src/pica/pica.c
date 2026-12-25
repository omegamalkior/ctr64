#include "pica_internal.h"
#include "debug_crumb.h"
#include "../core_host.h"

#include <malloc.h>
#include <math.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

#define SLOT_COUNT 2
#define CMDBUF_BYTES (512 * 1024)
#define POOL_BYTES (2 * 1024 * 1024)
/* GX queue entries. The queue is a plain array: it can only be emptied (queue_recycle) when the
 * GPU has done everything in it, and a full queue makes the next command wait for that - a whole
 * GPU drain mid-frame. With anti-aliasing a frame queues many transfers (shadow copies, target
 * moves, copies by transfer), 128 entries filled every few frames while the GPU was never idle at
 * a frame start: OoT on hardware waited 10-50 ms in bindUnit/stagedUpdate/moveToVram/allocStorage
 * every ~12 VIs (2026-11-10 profiles). Now 2048 entries (64 KB), emptied whenever the GPU is found
 * idle with a quarter in use (queue_reserve) or an eighth at a frame start. */
#define QUEUE_MAX 2048
#define TOP_FB_BYTES (240 * 400 * 3)

/* Display transfer used for presenting: tiled RGBA8 render target -> linear BGR8 LCD buffer. */
#define PRESENT_FLAGS                                                                     \
    (GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) |      \
     GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) | GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGB8) | \
     GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO))

typedef struct {
    u32 *cmd;
    u8 *pool;
    size_t pool_used;
    size_t pool_flushed;
    u64 fence; /* absolute queue position after which this slot's memory is free again */
} Slot;

static struct {
    Slot slots[SLOT_COUNT];
    u32 cmd_cap;
    size_t pool_cap;
    int cur;
    bool in_frame;
    gfxScreen_t lcd;
    bool wide; /* 800x240 top LCD wide mode */

    gxCmdQueue_s queue;
    u64 base; /* entries dropped by queue clears, so fences stay monotonic */

    u32 frame_no; /* frames begun */
    bool swap_pending;
    u64 present_fence, present_queued;
    u8 *top_fb[3];  /* presentation buffers, see top_buffers() */
    u8 *top_own[3]; /* the ones allocated here */
    size_t top_fb_bytes; /* allocated bytes per top_fb[] buffer */
    int top_next;   /* buffer the next transfer goes to */
    unsigned present_set; /* framebuffer register set used by the last present */

    aptHookCookie apt_cookie;

    u64 tick_begin, tick_last_begin;
    float wait_ms;
    u32 cmd_bytes;
    u64 frame_first_entry;
    PicaStats stats;
} P;

/* Present a completed transfer without waiting for another game frame. The producer
 * owns GX; this small worker only reads completion and submits LCD buffers. */
static Thread g_present_thread;
static LightLock g_present_lock;
static CondVar g_present_changed;
static bool g_present_stop;
static bool g_serial_gx; /* dev-only diagnostic: one outstanding GX job */
static bool g_ordered_gx; /* dev diagnostic: drain only between completion domains */
enum GxDomain { GX_DOMAIN_NONE, GX_DOMAIN_P3D, GX_DOMAIN_PPF, GX_DOMAIN_PSC };
static enum GxDomain g_last_domain;
static volatile unsigned g_present_phase;
static u64 g_present_ticks, g_present_max;
static unsigned g_present_count;
static void present_worker(void *arg);
static void present_drain(void);
static u8 *lcd_frame(int index);

static float ticks_to_ms(u64 ticks)
{
    return (float)ticks * 1000.0f / (float)SYSCLOCK_ARM11;
}

/* ---- queue / fences ------------------------------------------------------------------ */

unsigned long long pica_prof_ticks[2]; /* profiler: [0] waits for the GPU, [1] waits for VBlank */

static u64 queue_completed(void)
{
    return P.base + *(volatile u16 *)&P.queue.lastEntry;
}

static u64 queue_enqueued(void)
{
    return P.base + P.queue.numEntries;
}

/* GPU waits attributed to the breadcrumb that was current when they started (profiling) */
static struct {
    const char *where;
    u32 count;
    float ms;
} g_waits[8];

void pica_wait_report(FILE *f)
{
    for (int i = 0; i < 8 && g_waits[i].where; i++)
        fprintf(f, " %s %lu/%.2f", g_waits[i].where, (unsigned long)g_waits[i].count, g_waits[i].ms);
    memset(g_waits, 0, sizeof(g_waits));
    LightLock_Lock(&g_present_lock);
    fprintf(f, " present-mode %s gx-mode %s", g_present_thread ? "worker" : "legacy",
            g_serial_gx ? "serial" : g_ordered_gx ? "ordered" : "queued");
#ifdef CTR64_REMOTE
    extern bool ctr64_gsp_diag_ready(void);
    fprintf(f, " gsp-map %d", ctr64_gsp_diag_ready());
#endif
    if (g_present_count)
        fprintf(f, " present-ready %u/%.2f max %.2f ms", g_present_count,
                ticks_to_ms(g_present_ticks) / g_present_count, ticks_to_ms(g_present_max));
    g_present_ticks = g_present_max = 0;
    g_present_count = 0;
    LightLock_Unlock(&g_present_lock);
}

static void note_wait(const char *where, float ms)
{
    for (int i = 0; i < 8; i++)
        if (!g_waits[i].where || g_waits[i].where == where) {
            g_waits[i].where = where;
            g_waits[i].count++;
            g_waits[i].ms += ms;
            return;
        }
}

static void wait_fence(u64 fence)
{
    if (queue_completed() >= fence)
        return;
    const char *prev = ctr64_crumb;
    CRUMB("pica: wait_fence");
    const char *gprev = ctr64_gcrumb;
    ctr64_gcrumb = "pica: wait_fence";
    u64 t0 = svcGetSystemTick();
    int n = 0;
    while (queue_completed() < fence) {
        svcSleepThread(100000); /* 0.1 ms; GX completion is interrupt driven */
        if (++n % 20000 == 0) /* 2 s: report a stuck queue */
            printf("\x1b[25;0Hfence stuck: want %llu done %llu (base %llu last %u num %u max %u cur %u)\n",
                   fence, queue_completed(), P.base, P.queue.lastEntry, P.queue.numEntries,
                   P.queue.maxEntries, P.queue.curEntry);
    }
    P.wait_ms += ticks_to_ms(svcGetSystemTick() - t0);
    pica_prof_ticks[0] += svcGetSystemTick() - t0;
    P.stats.fence_waits++;
    P.stats.fence_ms += ticks_to_ms(svcGetSystemTick() - t0);
    note_wait(prev ? prev : "?", ticks_to_ms(svcGetSystemTick() - t0));
    ctr64_crumb = prev;
    ctr64_gcrumb = gprev;
}

/* Waits until the GX queue is idle. Re-checks every 1 ms: a wakeup between cores can get lost
 * (gfx_async.c WAKE_RECHECK_NS); an endless wait here hung the RetroArch core (2026-12-05). */
unsigned pica_queue_idle_polls; /* 1 ms polls that found the queue still busy (ra_glue.c stats) */
static void queue_wait_idle(void)
{
    const char *gprev = ctr64_gcrumb;
    ctr64_gcrumb = "pica: queue idle";
    while (!gxCmdQueueWait(&P.queue, 1000000))
        pica_queue_idle_polls++;
    ctr64_gcrumb = gprev;
}

/* Drops completed entries so the fixed-size queue never overflows. Only legal when idle. */
unsigned pica_queue_drains; /* full GX queue: waited for the GPU to finish everything (stats.log) */
static void queue_recycle(void)
{
    queue_wait_idle();
    LightLock_Lock(&g_present_lock);
    P.base += P.queue.numEntries; /* before Stop: stopping an idle queue clears it */
    gxCmdQueueStop(&P.queue);
    gxCmdQueueClear(&P.queue);
    gxCmdQueueRun(&P.queue);
    LightLock_Unlock(&g_present_lock);
}

/* profiler (prof.c): running totals in ticks. GPU idle: from the queue's completion callback
 * (all queued work done) to the next command added. */
static volatile unsigned long long g_idle_ticks, g_idle_since;
static volatile bool g_gpu_idle;

static void queue_done_cb(gxCmdQueue_s *q)
{
    (void)q;
    if (!g_gpu_idle) {
        g_idle_since = svcGetSystemTick();
        g_gpu_idle = true;
    }
}

static void gpu_busy_again(void)
{
    if (g_gpu_idle) {
        g_gpu_idle = false;
        g_idle_ticks += svcGetSystemTick() - g_idle_since;
    }
}

unsigned long long pica_prof_gpu_idle(void)
{
    const unsigned long long t = g_idle_ticks;
    return g_gpu_idle ? t + (svcGetSystemTick() - g_idle_since) : t;
}

unsigned pica_prof_presents(void)
{
    return P.stats.frames;
}

/* DEV ONLY (gputime.txt): every GX job runs alone - the GPU is idle before it is queued and
 * waited for before the next one - and its time is added up per submitting function + crumb
 * (stats: "gputime"). Serialises CPU and GPU: only for finding what the GPU spends time on. */
bool pica_gputime;
static struct {
    const char *fn, *crumb;
    u32 count;
    u64 ticks;
} g_gt[24];
static const char *g_gt_fn, *g_gt_crumb;
static u64 g_gt_t0;
static void gt_settle(void)
{
    /* done = when the queue went empty (queue_done_cb), not now: the CPU may have worked since */
    const u64 spin0 = svcGetSystemTick();
    while ((queue_completed() < queue_enqueued() || !g_gpu_idle) && svcGetSystemTick() - spin0 < SYSCLOCK_ARM11 / 5)
        ;
    if (!g_gt_fn)
        return;
    const u64 t = g_gpu_idle ? g_idle_since - g_gt_t0 : svcGetSystemTick() - g_gt_t0;
    for (int i = 0; i < 24; i++)
        if (!g_gt[i].fn || (g_gt[i].fn == g_gt_fn && g_gt[i].crumb == g_gt_crumb)) {
            g_gt[i].fn = g_gt_fn;
            g_gt[i].crumb = g_gt_crumb;
            g_gt[i].count++;
            g_gt[i].ticks += t;
            break;
        }
    g_gt_fn = NULL;
}
void pica_gputime_report(FILE *f)
{
    if (!pica_gputime)
        return;
    fprintf(f, "  gputime (ms/s):");
    for (int i = 0; i < 24 && g_gt[i].fn; i++)
        fprintf(f, " %s[%s] %lu/%.2f", g_gt[i].fn, g_gt[i].crumb ? g_gt[i].crumb : "-",
                (unsigned long)g_gt[i].count, ticks_to_ms(g_gt[i].ticks));
    fprintf(f, "\n");
    memset(g_gt, 0, sizeof(g_gt));
}

static bool g_fill_vram;
static const char *g_fill_who; /* DEV ONLY gputime: the fill's caller */

/* libctru reports a completion count, not per-entry fences. Preserve a completed
 * prefix across engines before allowing resources guarded by that count to be
 * reused. Same-engine jobs may remain batched. This must surround submissions,
 * not reservations: the FCRAM clear fallback submits a fill followed by a copy. */
static void queue_order_before(enum GxDomain domain)
{
    if (g_serial_gx || (g_ordered_gx && domain != g_last_domain))
        wait_fence(queue_enqueued());
}
#define QUEUE_SUBMIT(domain, call) do { \
    queue_order_before(domain); \
    call; \
    g_last_domain = domain; \
} while (0)
static void queue_reserve_tag(int entries, const char *fn);
#define queue_reserve(n) queue_reserve_tag((n), __func__)
static void queue_reserve_tag(int entries, const char *fn)
{
    if (pica_gputime) {
        gt_settle();
        g_gt_fn = fn;
        g_gt_crumb = ctr64_crumb;
        if (!strcmp(fn, "fill_any_impl") && g_fill_who) { /* fills: caller, and V(RAM)/F(CRAM) target */
            g_gt_fn = g_fill_who;
            g_gt_crumb = g_fill_vram ? "fill V" : "fill F";
        }
    }
    gpu_busy_again();
    if (P.queue.numEntries > QUEUE_MAX / 4 && queue_completed() == queue_enqueued())
        queue_recycle(); /* idle: free */
    if (P.queue.numEntries + entries <= P.queue.maxEntries) {
        g_gt_t0 = svcGetSystemTick();
        return;
    }
    pica_queue_drains++;
    wait_fence(queue_enqueued());
    queue_recycle();
    g_gt_t0 = svcGetSystemTick();
}

void pica_cache_flush(const void *p, u32 size)
{
    static int mode = 0; /* 0 = clean-only svcStore, 1 = svcFlush, 2 = GSPGPU_Flush */
    if (mode == 0) {
        if (R_SUCCEEDED(svcStoreProcessDataCache(CUR_PROCESS_HANDLE, (u32)p, size)))
            return;
        mode = 1;
    }
    if (mode == 1) {
        if (R_SUCCEEDED(svcFlushProcessDataCache(CUR_PROCESS_HANDLE, (u32)p, size)))
            return;
        mode = 2;
    }
    GSPGPU_FlushDataCache(p, size);
}

void pica_cache_invalidate(const void *p, u32 size)
{
    static bool direct = true;
    if (direct && R_SUCCEEDED(svcInvalidateProcessDataCache(CUR_PROCESS_HANDLE, (u32)p, size)))
        return;
    direct = false;
    GSPGPU_InvalidateDataCache(p, size);
}

int pica_gpucheck;
void pica_check(const char *fmt, ...)
{
    static int lines;
    if (lines >= 300)
        return;
    FILE *f = fopen("sdmc:/3ds/ctr64/gpucheck.log", "a");
    if (!f)
        return;
    extern unsigned ctr64_vi_count;
    va_list ap;
    va_start(ap, fmt);
    fprintf(f, "vi %u: ", ctr64_vi_count);
    vfprintf(f, fmt, ap);
    fputc('\n', f);
    va_end(ap);
    fclose(f);
    lines++;
}

/* DEV hang diagnosis: the last command lists handed to the GPU */
static struct {
    u32 addr, words;
    u64 pos; /* queue position of the list */
    u32 vi;
} g_subs[16];
static u32 g_sub_seq;

/* Closes the command list recorded so far and queues it for execution. */
#if defined(CTR64_RA)
void ctr64_gpu_gate_check(const char *where); /* ra/ra_glue.c */
#else
#define ctr64_gpu_gate_check(where) ((void)0)
#endif

static void submit_commands(void)
{
    Slot *s = &P.slots[P.cur];
    u32 *list;
    u32 words;

    if (!gpuCmdBufOffset)
        return;
    ctr64_gpu_gate_check("submit_commands");
    pica_state_flush_framebuffer();
    GPUCMD_Split(&list, &words);

    if (s->pool_used > s->pool_flushed) {
        pica_cache_flush(s->pool + s->pool_flushed, s->pool_used - s->pool_flushed);
        s->pool_flushed = s->pool_used;
    }
    queue_reserve(1);
    {
        extern unsigned ctr64_vi_count;
        u32 k = g_sub_seq++ & 15;
        g_subs[k].addr = osConvertVirtToPhys(list);
        g_subs[k].words = words;
        g_subs[k].pos = queue_enqueued();
        g_subs[k].vi = ctr64_vi_count;
    }
    QUEUE_SUBMIT(GX_DOMAIN_P3D, GX_ProcessCommandList(list, words * 4, GX_CMDLIST_FLUSH));
    P.cmd_bytes += words * 4;
}

/* Writes bytes at p to dir/name through a small heap buffer (the hang dump of linear memory
 * written straight from there left the old files on the SD card, Iggy 2026-11-21); returns the
 * bytes written. */
static u32 dump_file(const char *dir, const char *name, const void *p, u32 bytes)
{
    char path[160];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    remove(path);
    FILE *f = fopen(path, "wb");
    if (!f)
        return 0;
    static u8 chunk[16 * 1024];
    u32 done = 0;
    while (done < bytes) {
        u32 n = bytes - done < sizeof(chunk) ? bytes - done : sizeof(chunk);
        memcpy(chunk, (const u8 *)p + done, n);
        if (fwrite(chunk, 1, n, f) != n)
            break;
        done += n;
    }
    fclose(f);
    return done;
}

void pica_debug_dump(FILE *f, const char *dir, bool regs_only)
{
    if (regs_only)
        goto regs;
#ifdef CTR64_REMOTE
    extern void ctr64_gsp_debug(FILE *, const char *);
    ctr64_gsp_debug(f, dir);
#endif
    extern void pica_state_debug(FILE *f);
    fprintf(f, "GPU queue: completed %llu enqueued %llu (base %llu num %u cur %u last %u max %u)\n",
            queue_completed(), queue_enqueued(), P.base, P.queue.numEntries, P.queue.curEntry,
            P.queue.lastEntry, P.queue.maxEntries);
    for (u32 i = P.queue.lastEntry; i < P.queue.numEntries && i < P.queue.lastEntry + 4u; i++) {
        const gxCmdEntry_s *e = &P.queue.entries[i];
        fprintf(f, "  pending entry %lu: type %u args %08lx %08lx %08lx %08lx %08lx %08lx\n", (unsigned long)i,
                e->type, e->args[0], e->args[1], e->args[2], e->args[3], e->args[4], e->args[5]);
    }
    fprintf(f, "present: worker %d phase %u pending %d fence %llu next %d lcd pending %d\n",
            g_present_thread != NULL, g_present_phase, P.swap_pending, P.present_fence, P.top_next,
            (int)gspIsPresentPending(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM));
    fprintf(f, "slots (cmd phys, pool phys, pool used): cur %d frame %lu\n", P.cur, (unsigned long)P.frame_no);
    for (int i = 0; i < SLOT_COUNT; i++)
        fprintf(f, "  %d: %08lx %08lx %lu\n", i, osConvertVirtToPhys(P.slots[i].cmd),
                osConvertVirtToPhys(P.slots[i].pool), (unsigned long)P.slots[i].pool_used);
    fprintf(f, "submits (phys words pos vi):\n");
    for (u32 i = 0; i < 16; i++) {
        u32 k = (g_sub_seq + i) & 15;
        if (g_subs[k].words)
            fprintf(f, "  %08lx %lu %llu %lu\n", g_subs[k].addr, (unsigned long)g_subs[k].words, g_subs[k].pos,
                    (unsigned long)g_subs[k].vi);
    }
    pica_state_debug(f);
    fflush(f);
    if (!dir)
        return;
    for (int i = 0; i < SLOT_COUNT; i++) {
        char n[32];
        snprintf(n, sizeof(n), "cmd%d.bin", i);
        u32 a = dump_file(dir, n, P.slots[i].cmd, P.cmd_cap);
        snprintf(n, sizeof(n), "pool%d.bin", i);
        u32 b = dump_file(dir, n, P.slots[i].pool, P.pool_cap);
        fprintf(f, "dump slot %d: cmd %lu pool %lu bytes written\n", i, (unsigned long)a, (unsigned long)b);
        fflush(f);
    }
    fprintf(f, "dump files done\n");
    fflush(f);
    return;
regs:; /* GPU registers: a call of its own, last (Azahar asserts on some; GSP could block) */
    static const u32 ranges[][2] = {{0x1EF00000, 0x100}, {0x1EF00C00, 0x40}};
    /* not the PICA registers at 0x1EF01000: with the GPU hung, the whole console froze during
     * that read (Iggy 2026-11-21) */
    u32 *regs = calloc(0x1000 / 4, 4);
    if (!regs)
        return;
    for (int r = 0; r < 2; r++) {
        for (u32 o = 0; o < ranges[r][1]; o += 0x80)
            GSPGPU_ReadHWRegs(ranges[r][0] - 0x1EB00000 + o, regs + o / 4, 0x80);
        char n[32];
        snprintf(n, sizeof(n), "regs_%08lx.bin", ranges[r][0]);
        dump_file(dir, n, regs, ranges[r][1]);
        {
            fprintf(f, "regs %08lx:", ranges[r][0]);
            for (u32 o = 0; o < ranges[r][1]; o += 4)
                fprintf(f, " %08lx", regs[o / 4]);
            fprintf(f, "\n");
            fflush(f);
        }
    }
    free(regs);
    fprintf(f, "dump done\n");
    fflush(f);
}

/* ---- the N64 VI's gamma ------------------------------------------------------------------
 * A game can have the VI raise its output to the power 1/2 (VI_STATUS gamma bit; Chameleon Twist):
 * without it the picture is far too dark. The top screen's colour lookup table (the LCD
 * controller's, as Luma's screen filters use) does it for free. It is set back to the identity
 * while ctr64 is in the background and when the game or ctr64 ends. Dev switch nogamma.txt: off. */
#define LCD_TOP_LUT_INDEX 0x400480
#define LCD_TOP_LUT_ELEM 0x400484
static volatile bool g_gamma_want, g_gamma_shown, g_gamma_away;
static int g_gamma_off = -1;
static LightLock g_gamma_lock = 1; /* unlocked */

static void lut_write(bool gamma)
{
    /* The index register's auto-increment cannot be relied on: on hardware the table came out
     * shifted by one entry now and then, which put white in entry 0 (black showed as white, and
     * stayed so after ctr64 ended). Every entry gets its index written first, and the whole table
     * is read back and written again where it differs. */
    int bad = 0, pass;
    for (pass = 0; pass < 4; pass++) {
        bad = 0;
        for (u32 i = 0; i < 256; i++) {
            const u32 c = gamma ? (u32)lroundf(255.0f * sqrtf(i / 255.0f)) : i;
            const u32 want = c | c << 8 | c << 16;
            u32 v = i, r = ~0u;
            if (pass > 0) {
                GSPGPU_WriteHWRegs(LCD_TOP_LUT_INDEX, &v, 4);
                GSPGPU_ReadHWRegs(LCD_TOP_LUT_ELEM, &r, 4);
                if ((r & 0xFFFFFF) == want)
                    continue;
                bad++;
            }
            v = i;
            GSPGPU_WriteHWRegs(LCD_TOP_LUT_INDEX, &v, 4);
            v = want;
            GSPGPU_WriteHWRegs(LCD_TOP_LUT_ELEM, &v, 4);
        }
        if (pass > 0 && bad == 0)
            break;
    }
    extern void ctr64_log_line(const char *line);
    char line[96];
    snprintf(line, sizeof(line), "screen gamma %s (LCD table: %d checks, %d entries rewritten in the last)",
             gamma ? "on" : "off", pass, bad);
    ctr64_log_line(line);
}

static void gamma_update(void)
{
    LightLock_Lock(&g_gamma_lock);
    const bool on = g_gamma_want && !g_gamma_away;
    if (on != g_gamma_shown) {
        lut_write(on);
        g_gamma_shown = on;
    }
    LightLock_Unlock(&g_gamma_lock);
}

bool pica_lcd_gamma_on(void)
{
    return g_gamma_want;
}

void pica_lcd_gamma(bool on)
{
    if (g_gamma_off < 0) {
        FILE *f = fopen("sdmc:/3ds/ctr64/nogamma.txt", "r");
        g_gamma_off = f != NULL;
        if (f)
            fclose(f);
    }
    on = on && !g_gamma_off;
    if (on == g_gamma_want)
        return;
    g_gamma_want = on;
    gamma_update();
}

static void apt_hook(APT_HookType type, void *param)
{
    (void)param;
    if (type == APTHOOK_ONSUSPEND || type == APTHOOK_ONEXIT) {
        wait_fence(queue_enqueued());
        present_drain();
    }
    if (type == APTHOOK_ONSUSPEND || type == APTHOOK_ONSLEEP || type == APTHOOK_ONEXIT) {
        g_gamma_away = true;
        gamma_update();
    } else if (type == APTHOOK_ONRESTORE || type == APTHOOK_ONWAKEUP) {
        g_gamma_away = false;
        gamma_update();
    }
}

/* ---- device ---------------------------------------------------------------------------- */

bool pica_init(void)
{
    {
        FILE *f = fopen("sdmc:/3ds/ctr64/serialgx.txt", "r");
        g_serial_gx = f != NULL;
        if (f)
            fclose(f);
        f = fopen("sdmc:/3ds/ctr64/orderedgx.txt", "r");
        g_ordered_gx = f != NULL;
        if (f)
            fclose(f);
        g_last_domain = GX_DOMAIN_NONE;
    }
    {
        FILE *f = fopen("sdmc:/3ds/ctr64/gpucheck.txt", "r");
        pica_gpucheck = f != NULL;
        if (f)
            fclose(f);
    }
    memset(&P, 0, sizeof(P));
    const bool legacy_layout = ctr64_app_mem_size() <= 64u * 1024 * 1024;
    P.cmd_cap = legacy_layout ? (128 * 1024) : CMDBUF_BYTES;
    P.pool_cap = legacy_layout ? (256 * 1024) : POOL_BYTES;
    LightLock_Init(&g_present_lock);
    CondVar_Init(&g_present_changed);
    g_present_stop = false;
    for (int i = 0; i < SLOT_COUNT; i++) {
        P.slots[i].cmd = linearMemAlign(P.cmd_cap, 16);
        P.slots[i].pool = linearMemAlign(P.pool_cap, 128);
        if (!P.slots[i].cmd || !P.slots[i].pool)
            return false;
    }
    P.queue.maxEntries = QUEUE_MAX;
    P.queue.entries = malloc(QUEUE_MAX * sizeof(gxCmdEntry_s));
    if (!P.queue.entries)
        return false;
    GX_BindQueue(&P.queue);
    gxCmdQueueSetCallback(&P.queue, queue_done_cb, NULL);
    gxCmdQueueRun(&P.queue);
    aptHook(&P.apt_cookie, apt_hook, NULL);
    P.cur = SLOT_COUNT - 1;
#if defined(CTR64_RA)
    /* RetroArch core: no present thread. RetroArch owns the screens, and ctr64's GX queue is bound
     * only inside retro_run (pica_ra_bind); a thread presenting on its own clock wrote into
     * RetroArch's state (0.9.4 port: a video-worker crash or a stop in ~1 of 5 New 3DS runs). */
    const bool late_present = true;
#else
    FILE *legacy = fopen("sdmc:/3ds/ctr64/latepresent.txt", "r");
    const bool late_present = legacy != NULL;
    if (legacy)
        fclose(legacy);
#endif
    if (!late_present) {
        s32 priority = 0x30;
        svcGetThreadPriority(&priority, CUR_THREAD_HANDLE);
        g_present_thread = threadCreate(present_worker, NULL, 8 * 1024, priority - 1, -2, false);
    }
    return true;
}

void pica_exit(void)
{
    wait_fence(queue_enqueued());
    present_drain();
    if (g_present_thread) {
        LightLock_Lock(&g_present_lock);
        g_present_stop = true;
        CondVar_Signal(&g_present_changed);
        LightLock_Unlock(&g_present_lock);
        threadJoin(g_present_thread, U64_MAX);
        threadFree(g_present_thread);
        g_present_thread = NULL;
    }
    queue_wait_idle();
    gxCmdQueueStop(&P.queue);
    gxCmdQueueClear(&P.queue);
    GX_BindQueue(NULL);
    aptUnhook(&P.apt_cookie);
    pica_lcd_gamma(false);
    free(P.queue.entries);
    if (P.top_fb[2]) { /* stop LCD reads before freeing our presentation buffers */
        gfxScreenSwapBuffers(P.lcd, false);
        gspWaitForVBlank();
    }
    for (int i = 0; i < 3; i++)
        if (P.top_own[i])
            linearFree(P.top_own[i]);
    for (int i = 0; i < SLOT_COUNT; i++) {
        linearFree(P.slots[i].cmd);
        linearFree(P.slots[i].pool);
    }
    memset(&P, 0, sizeof(P));
}

void pica_wait_idle(void)
{
    wait_fence(queue_enqueued());
}

const PicaStats *pica_stats(void)
{
    return &P.stats;
}

void pica_stats_reset_vblank(void)
{
    P.stats.vblank_waits = 0;
    P.stats.vblank_ms = 0;
    P.stats.fence_waits = 0;
    P.stats.fence_ms = 0;
}

/* ---- frames ---------------------------------------------------------------------------- */

void pica_frame_begin(void)
{
    ctr64_gpu_gate_check("pica_frame_begin");
    u64 now = svcGetSystemTick();

    if (P.tick_last_begin)
        P.stats.frame_ms = ticks_to_ms(now - P.tick_last_begin);
    P.tick_last_begin = now;
    P.wait_ms = 0;
    P.cmd_bytes = 0;

    P.cur = (P.cur + 1) % SLOT_COUNT;
    Slot *s = &P.slots[P.cur];
    wait_fence(s->fence); /* the GPU is done with everything this slot recorded before */
    P.frame_no++; /* so frame frame_no - 2 (and everything before) is complete */

    if (queue_completed() == queue_enqueued() && P.queue.numEntries > QUEUE_MAX / 8)
        queue_recycle();

    s->pool_used = s->pool_flushed = 0;
    GPUCMD_SetBuffer(s->cmd, P.cmd_cap / 4, 0);
    pica_state_reset();
    P.frame_first_entry = queue_enqueued();
    P.tick_begin = svcGetSystemTick();
    P.in_frame = true;
}

static u32 present_fmt(gfxScreen_t lcd)
{
    /* libctru gfxPresentFramebuffer: BIT(6) (0x40) is set ONLY for 400px 2D top LCD;
     * 800px wide mode and bottom LCD both omit 0x40. */
    return GSP_BGR8_OES | (lcd == GFX_TOP && !P.wide ? 0x40 : 0) | 0x100;
}

/* Three owned BGR8 buffers, 240x400 (or 240x800 in wide mode) in LCD column order. The menu
 * uses libctru's buffers independently, so either LCD can display a completed game frame. */
static bool top_buffers(void)
{
    const size_t need = 240u * (P.wide ? 800u : 400u) * 3u;
    if (P.top_fb[2] && P.top_fb_bytes == need) return true;
    for (int i = 0; i < 3; i++) {
        if (P.top_own[i]) linearFree(P.top_own[i]);
        P.top_fb[i] = P.top_own[i] = NULL;
    }
    P.top_fb_bytes = 0;
    for (int i = 0; i < 3; i++) {
        P.top_fb[i] = P.top_own[i] = linearAlloc(need);
        if (!P.top_fb[i]) {
            for (int j = 0; j <= i; j++) {
                if (P.top_own[j]) linearFree(P.top_own[j]);
                P.top_fb[j] = P.top_own[j] = NULL;
            }
            return false;
        }
    }
    P.top_fb_bytes = need;
    P.top_next = 0;
    return true;
}

void pica_set_wide(bool wide)
{
    if (wide == P.wide) return;
    pica_flush();
    pica_wait_idle();
    present_drain();
    if (P.swap_pending) {
        wait_fence(P.present_fence);
        P.swap_pending = false;
    }
    if (P.top_fb[2]) { /* stop LCD reads before freeing our presentation buffers */
        gfxScreenSwapBuffers(P.lcd, false);
        gspWaitForVBlank();
    } else {
        gspWaitForVBlank();
    }
    for (int i = 0; i < 3; i++) {
        if (P.top_own[i]) linearFree(P.top_own[i]);
        P.top_fb[i] = P.top_own[i] = NULL;
    }
    P.top_fb_bytes = 0;
    P.top_next = 0;
    P.wide = wide;
    gfxSetWide(wide && P.lcd == GFX_TOP);
    gfxSetScreenFormat(GFX_TOP, GSP_BGR8_OES);
    gfxSetDoubleBuffering(GFX_TOP, true);
    /* Commit the new 400px/800px mode to GSP immediately with a clean black frame */
    {
        u16 fw = 0, fh = 0;
        u8 *fb = gfxGetFramebuffer(GFX_TOP, GFX_LEFT, &fw, &fh);
        if (fb && fw && fh)
            memset(fb, 0, (size_t)fw * fh * 3u);
    }
    gfxSwapBuffers();
    gspWaitForVBlank();
}

/* LCD columns are contiguous. A 40-column offset selects the central 320x240
 * image without changing the render target or copying pixels on the CPU. */
static u8 *lcd_frame(int index)
{
    return P.top_fb[index] + (P.lcd == GFX_BOTTOM ? 40 * 240 * 3 : 0);
}

/* Called with emulation/video work drained. Keep the completed frame alive while
 * both LCDs exchange roles; menu drawing never shares these presentation buffers. */
void pica_set_output(gfxScreen_t lcd)
{
    if (lcd == P.lcd) return;
    pica_flush();
    pica_wait_idle();
    present_drain();
    if (P.swap_pending) {
        wait_fence(P.present_fence);
        P.present_set ^= 1;
        gspPresentBuffer(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM,
                         P.present_set, lcd_frame(P.top_next), lcd_frame(P.top_next),
                         240 * 3, present_fmt(P.lcd));
        P.top_next = (P.top_next + 1) % 3;
        P.swap_pending = false;
    }
    gspWaitForVBlank();
    P.lcd = lcd;
    gfxSetWide(P.wide && lcd == GFX_TOP);
    gfxSetScreenFormat(lcd, GSP_BGR8_OES);
    gfxSetDoubleBuffering(lcd, true);
    if (P.top_fb[2]) {
        const int last = (P.top_next + 2) % 3;
        P.present_set ^= 1;
        gspPresentBuffer(lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM,
                         P.present_set, lcd_frame(last), lcd_frame(last),
                         240 * 3, present_fmt(lcd));
        gspWaitForVBlank();
    }
}

const void *pica_top_latest(unsigned *bytes)
{
    if (!P.top_fb[2])
        return NULL;
    /* the one presented last: what the LCD shows. A transfer still waiting to be presented may
     * not have landed yet (Star Fox: the remote SHOT showed a torn image with a doubled ship
     * that the LCD never did) */
    void *p = lcd_frame((P.top_next + 2) % 3);
    const unsigned n = 240u * (P.lcd == GFX_TOP ? (P.wide ? 800u : 400u) : 320u) * 3u;
    GSPGPU_InvalidateDataCache(p, n);
    *bytes = n;
    return p;
}

/* DEV: flashwatch.txt - every finished top screen image is sampled (a 50x30 grid); one whose top
 * third turned black while the middle did not (a "band", Kirby 64 cutscene on hardware) is
 * written to sdmc:/3ds/ctr64/flash_<vi>.raw (BGR8 LCD columns, up to 8), with the image before
 * it as flash_<vi>_prev.raw. No waits added: the image is complete when it is presented. */
int pica_flashwatch = -1;
static void flash_check(const u8 *fb)
{
    extern unsigned ctr64_vi_count;
    extern bool prof_write_file(const char *path, void *data, unsigned size);
    static u8 *prev;
    static int saved;
    if (pica_flashwatch < 0) {
        FILE *f = fopen("sdmc:/3ds/ctr64/flashwatch.txt", "r");
        pica_flashwatch = f != NULL;
        if (f)
            fclose(f);
    }
    if (!pica_flashwatch || saved >= 8)
        return;
    GSPGPU_InvalidateDataCache((void *)fb, TOP_FB_BYTES);
    /* LCD layout: column x holds 240 pixels, screen row y at index 239 - y */
    u32 dark[3] = {0, 0, 0}, n[3] = {0, 0, 0};
    for (u32 x = 4; x < 400; x += 8)
        for (u32 y = 4; y < 240; y += 8) {
            const u8 *p = fb + (x * 240 + 239 - y) * 3;
            const u32 band = y < 80 ? 0 : y < 160 ? 1 : 2;
            n[band]++;
            dark[band] += p[0] + p[1] + p[2] < 24;
        }
    static u32 last_top = ~0u;
    const u32 top = dark[0] * 100 / n[0], mid = dark[1] * 100 / n[1];
    if (last_top != ~0u && top >= last_top + 25 && mid < 80 && prev) {
        char path[64];
        u8 *a = malloc(TOP_FB_BYTES), *b = malloc(TOP_FB_BYTES);
        if (a && b) {
            memcpy(a, fb, TOP_FB_BYTES);
            memcpy(b, prev, TOP_FB_BYTES);
            snprintf(path, sizeof(path), "sdmc:/3ds/ctr64/flash_%u.raw", ctr64_vi_count);
            if (!prof_write_file(path, a, TOP_FB_BYTES))
                free(a);
            snprintf(path, sizeof(path), "sdmc:/3ds/ctr64/flash_%u_prev.raw", ctr64_vi_count);
            if (!prof_write_file(path, b, TOP_FB_BYTES))
                free(b);
            saved++;
        } else {
            free(a);
            free(b);
        }
    }
    last_top = top;
    if (!prev)
        prev = malloc(TOP_FB_BYTES);
    if (prev)
        memcpy(prev, fb, TOP_FB_BYTES);
}

/* No GX calls here: queue recycling and the completion snapshot share this lock. */
static void present_worker(void *arg)
{
    (void)arg;
    LightLock_Lock(&g_present_lock);
    while (!g_present_stop) {
        while (!P.swap_pending && !g_present_stop) {
            g_present_phase = 0;
            /* Recheck even if a cross-core wakeup was lost (as for the gfx worker). */
            CondVar_WaitTimeout(&g_present_changed, &g_present_lock, 1000000);
        }
        if (g_present_stop)
            break;
        const bool gpu_pending = queue_completed() < P.present_fence;
        const bool lcd_pending = gspIsPresentPending(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM);
        if (gpu_pending || lcd_pending) {
            g_present_phase = gpu_pending ? 1 : 2;
            LightLock_Unlock(&g_present_lock);
            svcSleepThread(250000); /* poll at 0.25 ms intervals while a transfer is pending */
            LightLock_Lock(&g_present_lock);
            continue;
        }
        g_present_phase = 3;
        const u64 latency = svcGetSystemTick() - P.present_queued;
        g_present_ticks += latency;
        if (latency > g_present_max) g_present_max = latency;
        g_present_count++;
        P.present_set ^= 1;
        gspPresentBuffer(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM, P.present_set, lcd_frame(P.top_next), lcd_frame(P.top_next),
                         240 * 3, present_fmt(P.lcd));
        P.top_next = (P.top_next + 1) % 3;
        P.swap_pending = false;
        CondVar_Broadcast(&g_present_changed);
    }
    LightLock_Unlock(&g_present_lock);
}

static void present_drain(void)
{
    if (!g_present_thread)
        return;
    LightLock_Lock(&g_present_lock);
    while (P.swap_pending)
        CondVar_WaitTimeout(&g_present_changed, &g_present_lock, 1000000);
    LightLock_Unlock(&g_present_lock);
}

void pica_frame_end(const PicaTarget *screen, gfxScreen_t lcd)
{
    Slot *s = &P.slots[P.cur];

    if (!P.in_frame)
        return;
    submit_commands();
    P.stats.cpu_ms = ticks_to_ms(svcGetSystemTick() - P.tick_begin);

    /* Legacy fallback when the presentation worker is unavailable (latepresent.txt for A/B).
     * Triple-buffered presentation. The previous frame's transfer is presented once it has
     * landed; GSP latches it at the next VBlank. Only if the present before that is still
     * unlatched (we are running faster than 60 Hz) do we wait for VBlank. That keeps the
     * buffer shown on screen, the one waiting to be latched and the one transferred into next
     * distinct, so the CPU never blocks on VBlank while emulation runs below full speed. */
    present_drain();
    if (!g_present_thread && P.swap_pending) {
        wait_fence(P.present_fence);
        if (P.lcd == GFX_TOP && pica_flashwatch)
            flash_check(P.top_fb[P.top_next]);
        if (gspIsPresentPending(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM)) {
            CRUMB("pica: vblank");
            u64 t0 = svcGetSystemTick();
            gspWaitForVBlank();
            P.stats.vblank_waits++;
            P.stats.vblank_ms += ticks_to_ms(svcGetSystemTick() - t0);
            pica_prof_ticks[1] += svcGetSystemTick() - t0;
        }
        LightLock_Lock(&g_present_lock);
        const u64 latency = svcGetSystemTick() - P.present_queued;
        g_present_ticks += latency;
        if (latency > g_present_max) g_present_max = latency;
        g_present_count++;
        LightLock_Unlock(&g_present_lock);
        P.present_set ^= 1;
        gspPresentBuffer(P.lcd == GFX_TOP ? GSP_SCREEN_TOP : GSP_SCREEN_BOTTOM, P.present_set, lcd_frame(P.top_next), lcd_frame(P.top_next),
                         240 * 3, present_fmt(P.lcd));
        P.top_next = (P.top_next + 1) % 3;
        P.swap_pending = false;
    }

    if (g_present_thread && P.top_fb[2] && P.lcd == GFX_TOP && !P.wide && pica_flashwatch)
        flash_check(P.top_fb[(P.top_next + 2) % 3]);
#if defined(CTR64_RA)
    screen = NULL; /* RetroArch core: RetroArch owns the screens (video.c's self-test frame stays off) */
#endif
    if (screen && lcd == P.lcd && top_buffers()) {
        u32 dim = GX_BUFFER_DIM(screen->width, screen->height);
        queue_reserve(1);
        QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_DisplayTransfer((u32 *)screen->color, dim, (u32 *)P.top_fb[P.top_next], dim, PRESENT_FLAGS));
        LightLock_Lock(&g_present_lock);
        P.present_fence = queue_enqueued();
        P.present_queued = svcGetSystemTick();
        P.swap_pending = true;
        CondVar_Signal(&g_present_changed);
        LightLock_Unlock(&g_present_lock);
    }

    s->fence = queue_enqueued();
    GPUCMD_SetBuffer(NULL, 0, 0);
    P.in_frame = false;

    P.stats.frames++;
    P.stats.fence_wait_ms = P.wait_ms;
    P.stats.cmd_bytes = P.cmd_bytes;
    P.stats.queue_entries = (u32)(queue_enqueued() - P.frame_first_entry);
}

u32 pica_frame_number(void)
{
    return P.frame_no;
}

bool pica_in_frame(void)
{
    return P.in_frame;
}

void pica_flush(void)
{
    if (P.in_frame)
        submit_commands();
}

void pica_untile_rgba8(const void *src, u16 width, u16 rows, void *dst)
{
    PICA_CHECK(!width || !rows || (width & 7) || (rows & 7) || width > 1024 || rows > 1024, "%s %ux%u", __func__, width, rows);
    pica_flush();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_DisplayTransfer((u32 *)src, GX_BUFFER_DIM(width, rows), (u32 *)dst, GX_BUFFER_DIM(width, rows),
                       GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) |
                           GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) |
                           GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGBA8) | GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO)));
    wait_fence(queue_enqueued());
    pica_cache_invalidate(dst, (u32)width * rows * 4);
}

static u32 xfer_fmt(u32 bpp) { return bpp == 2 ? GX_TRANSFER_FMT_RGB5A1 : GX_TRANSFER_FMT_RGBA8; }

/* As pica_untile_rgba8, but only queued (after everything submitted so far). Before reading dst:
 * pica_wait_fence(pica_fence() taken right after this call), then pica_cache_invalidate. */
void pica_untile_async(const void *src, u16 width, u16 rows, void *dst, u32 bpp)
{
    PICA_CHECK(!width || !rows || (width & 7) || (rows & 7) || width > 1024 || rows > 1024, "%s %ux%u", __func__, width, rows);
    pica_flush();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_DisplayTransfer((u32 *)src, GX_BUFFER_DIM(width, rows), (u32 *)dst, GX_BUFFER_DIM(width, rows),
                       GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) |
                           GX_TRANSFER_IN_FORMAT(xfer_fmt(bpp)) | GX_TRANSFER_OUT_FORMAT(xfer_fmt(bpp)) |
                           GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO)));
}

#if defined(CTR64_RA)
/* RetroArch core: the presented image as linear RGB565 for RetroArch (ra/ra_glue.c) */
void pica_untile_rgb565_async(const void *src, u16 width, u16 rows, void *dst)
{
    pica_flush();
    queue_reserve(1);
    GX_DisplayTransfer((u32 *)src, GX_BUFFER_DIM(width, rows), (u32 *)dst, GX_BUFFER_DIM(width, rows),
                       GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) |
                           GX_TRANSFER_IN_FORMAT(GX_TRANSFER_FMT_RGBA8) |
                           GX_TRANSFER_OUT_FORMAT(GX_TRANSFER_FMT_RGB565) | GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO));
}

/* RetroArch core: ctr64's GX queue is libctru's current one only inside retro_run */
void pica_ra_bind(bool on)
{
    GX_BindQueue(on ? &P.queue : NULL);
}

/* RetroArch core: closes the frame in progress without presenting (everything built so far is
 * submitted). The next GPU call begins a new frame and with it sets all GPU state again, so
 * RetroArch may use the GPU in between (ra/ra_glue.c parks the graphics thread around it). */
void pica_ra_park(void)
{
    if (!P.in_frame)
        return;
    submit_commands();
    P.slots[P.cur].fence = queue_enqueued();
    GPUCMD_SetBuffer(NULL, 0, 0);
    P.in_frame = false;
}
#endif

/* 2x2 box downscale of a tiled RGBA8 (bpp 4) or RGBA5551 (2) image (width x rows, multiples of 16) into a linear
 * (width/2) x (rows/2) image, queued after everything submitted so far: the transfer engine's
 * supersampling resolve, the average bilinear sampling at exactly half size gives */
void pica_downscale2(const void *src, u16 width, u16 rows, void *dst, u32 bpp)
{
    PICA_CHECK(!width || !rows || (width & 7) || (rows & 7) || width > 1024 || rows > 1024, "%s %ux%u", __func__, width, rows);
    pica_flush();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_DisplayTransfer((u32 *)src, GX_BUFFER_DIM(width, rows), (u32 *)dst, GX_BUFFER_DIM(width / 2, rows / 2),
                       GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(0) | GX_TRANSFER_RAW_COPY(0) |
                           GX_TRANSFER_IN_FORMAT(xfer_fmt(bpp)) | GX_TRANSFER_OUT_FORMAT(xfer_fmt(bpp)) |
                           GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_XY)));
}

/* linear RGBA8 or RGBA5551 (width x rows, multiples of 8) to tiled, queued after everything submitted so far */
void pica_tile(const void *src, u16 width, u16 rows, void *dst, u32 bpp)
{
    PICA_CHECK(!width || !rows || (width & 7) || (rows & 7) || width > 1024 || rows > 1024, "%s %ux%u", __func__, width, rows);
    pica_flush();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_DisplayTransfer((u32 *)src, GX_BUFFER_DIM(width, rows), (u32 *)dst, GX_BUFFER_DIM(width, rows),
                       GX_TRANSFER_FLIP_VERT(0) | GX_TRANSFER_OUT_TILED(1) | GX_TRANSFER_RAW_COPY(0) |
                           GX_TRANSFER_IN_FORMAT(xfer_fmt(bpp)) | GX_TRANSFER_OUT_FORMAT(xfer_fmt(bpp)) |
                           GX_TRANSFER_SCALING(GX_TRANSFER_SCALE_NO)));
}

u64 pica_fence(void)
{
    return queue_enqueued();
}

void pica_wait_fence(u64 fence)
{
    wait_fence(fence);
}

void pica_reserve(u32 cmd_bytes, size_t pool_bytes)
{
    Slot *s = &P.slots[P.cur];
    u32 cmd_used = (u32)(gpuCmdBuf - s->cmd + gpuCmdBufOffset) * 4;

    if (cmd_used + cmd_bytes + 256 <= P.cmd_cap && s->pool_used + pool_bytes + 128 <= P.pool_cap)
        return;
    /* Out of room: hand everything to the GPU, wait for it, then reuse the slot from the start.
     * The GPU keeps its register state, so the shadow state stays valid. */
    submit_commands();
    wait_fence(queue_enqueued());
    GPUCMD_SetBuffer(s->cmd, P.cmd_cap / 4, 0);
    s->pool_used = s->pool_flushed = 0;
}

bool pica_room(u32 cmd_bytes, size_t pool_bytes)
{
    Slot *s = &P.slots[P.cur];
    u32 cmd_used = (u32)(gpuCmdBuf - s->cmd + gpuCmdBufOffset) * 4;
    return cmd_used + cmd_bytes + 256 <= P.cmd_cap && s->pool_used + pool_bytes + 128 <= P.pool_cap;
}

void *pica_frame_alloc(size_t size, size_t align)
{
    Slot *s = &P.slots[P.cur];
    size_t at = (s->pool_used + align - 1) & ~(align - 1);

    if (at + size > P.pool_cap)
        return NULL;
    s->pool_used = at + size;
    return s->pool + at;
}

/* ---- render targets ---------------------------------------------------------------------- */

static u32 color_bytes_per_pixel(GPU_COLORBUF fmt)
{
    switch (fmt) {
    case GPU_RB_RGBA8: return 4;
    case GPU_RB_RGB8: return 3;
    default: return 2;
    }
}

static u32 depth_bytes_per_pixel(GPU_DEPTHBUF fmt)
{
    switch (fmt) {
    case GPU_RB_DEPTH24_STENCIL8: return 4;
    case GPU_RB_DEPTH24: return 3;
    default: return 2;
    }
}

bool pica_target_create(PicaTarget *t, u16 width, u16 height, GPU_COLORBUF color_fmt,
                        bool with_depth, vramAllocPos bank)
{
    memset(t, 0, sizeof(*t));
    t->width = width;
    t->height = height;
    t->color_fmt = color_fmt;
    t->depth_fmt = GPU_RB_DEPTH24_STENCIL8;
    t->color = vramAllocAt((u32)width * height * color_bytes_per_pixel(color_fmt), bank);
    if (!t->color)
        return false;
    if (with_depth) {
        u32 size = (u32)width * height * depth_bytes_per_pixel(t->depth_fmt);
        /* Opposite bank first: color and depth then stream from different VRAM banks. */
        t->depth = vramAllocAt(size, bank ^ VRAM_ALLOC_ANY);
        if (!t->depth)
            t->depth = vramAllocAt(size, VRAM_ALLOC_ANY);
        if (!t->depth) {
            vramFree(t->color);
            t->color = NULL;
            return false;
        }
    }
    return true;
}

static bool is_vram(const void *p);

/* A color-only target in FCRAM (linear memory): for one drawn once per frame, leaving the VRAM to
 * the game's frame buffers */
bool pica_target_create_linear(PicaTarget *t, u16 width, u16 height, GPU_COLORBUF color_fmt)
{
    memset(t, 0, sizeof(*t));
    t->width = width;
    t->height = height;
    t->color_fmt = color_fmt;
    t->depth_fmt = GPU_RB_DEPTH24_STENCIL8;
    const u32 bytes = (u32)width * height * color_bytes_per_pixel(color_fmt);
    t->color = linearMemAlign(bytes, 0x80);
    if (!t->color)
        return false;
    memset(t->color, 0, bytes);
    pica_cache_flush(t->color, bytes);
    return true;
}

void pica_target_destroy(PicaTarget *t)
{
    if (t->color && !is_vram(t->color))
        linearFree(t->color);
    else if (t->color)
        vramFree(t->color);
    if (t->depth)
        vramFree(t->depth);
    memset(t, 0, sizeof(*t));
}

static u16 fill_control(u32 bytes_per_pixel)
{
    /* bit 0 starts the fill; bits 8-9 select 16/24/32-bit pixels */
    return BIT(0) | ((bytes_per_pixel == 4 ? 2 : bytes_per_pixel == 3 ? 1 : 0) << 8);
}

/* GX_MemoryFill into FCRAM (render targets that do not fit in VRAM, e.g. anti-aliasing) is
 * tested at start-up (pica_fill_selftest): Azahar fills any memory; if the real GPU leaves FCRAM
 * untouched, FCRAM is filled by copying instead: a VRAM scratch block is filled, copied to the
 * start of the target, then the filled part is copied after itself, doubling each time. */
#define FILL_SCRATCH_BYTES (64 * 1024)
bool pica_noclrdraw; /* dev switch noclrdraw.txt: FCRAM color clears by copies (video_clear_draw) */
static int g_fcram_fill = 1;   /* 1: GX_MemoryFill works on FCRAM; 0: copy fallback */
static void *g_fill_scratch;   /* VRAM */
char pica_fill_report[96] = "fill self-test not run";

static bool is_vram(const void *p)
{
    return (u32)p >= 0x1F000000 && (u32)p < 0x1F600000;
}

/* fills [p, p + bytes) with value in fill_control(bpp) units, queued after the work so far */
#define fill_any(p, b, v, bpp) (g_fill_who = __func__, fill_any_impl((p), (b), (v), (bpp)))
static void fill_any_impl(void *p, u32 bytes, u32 value, u32 bpp)
{
    if (!bytes)
        return;
    PICA_CHECK(((u32)p & 7) || (bytes & 15), "fill %p bytes %lu (%s)", p, (unsigned long)bytes, g_fill_who);
    g_fill_vram = is_vram(p);
    if (is_vram(p) || g_fcram_fill || !g_fill_scratch) {
        queue_reserve(1);
        QUEUE_SUBMIT(GX_DOMAIN_PSC, GX_MemoryFill((u32 *)p, value, (u32 *)((u8 *)p + bytes), fill_control(bpp), NULL, 0, NULL, 0));
        return;
    }
    u32 first = bytes < FILL_SCRATCH_BYTES ? bytes : FILL_SCRATCH_BYTES;
    queue_reserve(2);
    QUEUE_SUBMIT(GX_DOMAIN_PSC, GX_MemoryFill((u32 *)g_fill_scratch, value, (u32 *)((u8 *)g_fill_scratch + first), fill_control(bpp), NULL, 0, NULL, 0));
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)g_fill_scratch, 0, (u32 *)p, 0, first, GX_TRANSFER_RAW_COPY(1)));
    for (u32 done = first; done < bytes;) {
        u32 n = done < bytes - done ? done : bytes - done;
        queue_reserve(1);
        QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)p, 0, (u32 *)((u8 *)p + done), 0, n, GX_TRANSFER_RAW_COPY(1)));
        done += n;
    }
}

/* Does GX_MemoryFill reach FCRAM on this GPU? Logged in core.log (pica_fill_report). The
 * dev switch file nofcramfill.txt forces the copy fallback (to test it in Azahar). */
void pica_fill_selftest(void)
{
    const u32 bytes = 4096;
    u32 *buf = linearMemAlign(bytes, 128);
    if (!g_fill_scratch) {
        g_fill_scratch = vramAllocAt(FILL_SCRATCH_BYTES, VRAM_ALLOC_B);
        if (!g_fill_scratch)
            g_fill_scratch = vramAlloc(FILL_SCRATCH_BYTES);
    }
    if (!buf) {
        snprintf(pica_fill_report, sizeof(pica_fill_report), "fill self-test: no memory");
        return;
    }
    memset(buf, 0, bytes);
    pica_cache_flush(buf, bytes);
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PSC, GX_MemoryFill(buf, 0x5A3C1E0Fu, buf + bytes / 4, fill_control(4), NULL, 0, NULL, 0));
    wait_fence(queue_enqueued());
    pica_cache_invalidate(buf, bytes);
    u32 good = 0;
    for (u32 i = 0; i < bytes / 4; i++)
        good += buf[i] == 0x5A3C1E0Fu;
    g_fcram_fill = good == bytes / 4;
    FILE *f = fopen("sdmc:/3ds/ctr64/nofcramfill.txt", "r");
    if (f) {
        fclose(f);
        g_fcram_fill = 0;
    }
    /* check the fallback too */
    memset(buf, 0, bytes);
    pica_cache_flush(buf, bytes);
    const int keep = g_fcram_fill;
    g_fcram_fill = 0;
    fill_any(buf, bytes, 0x0F1E3C5Au, 4);
    g_fcram_fill = keep;
    wait_fence(queue_enqueued());
    pica_cache_invalidate(buf, bytes);
    u32 good2 = 0;
    for (u32 i = 0; i < bytes / 4; i++)
        good2 += buf[i] == 0x0F1E3C5Au;
    snprintf(pica_fill_report, sizeof(pica_fill_report), "GPU fill into FCRAM: %lu/%lu words; copy fallback %lu/%lu; using %s",
             (unsigned long)good, (unsigned long)(bytes / 4), (unsigned long)good2, (unsigned long)(bytes / 4),
             g_fcram_fill ? "fill" : "copies");
    linearFree(buf);
}

void pica_clear(const PicaTarget *t, u32 rgba, bool clear_depth, u32 depth24)
{
    const u32 rgba8 = rgba;
    u32 pixels = (u32)t->width * t->height;
    u32 cbpp = color_bytes_per_pixel(t->color_fmt);
    u32 *c0 = (u32 *)t->color, *c1 = (u32 *)((u8 *)t->color + pixels * cbpp);

    if (t->color_fmt == GPU_RB_RGBA5551) /* 0xRRGGBBAA -> the 16 bits */
        rgba = (rgba >> 16 & 0xF800) | (rgba >> 13 & 0x07C0) | (rgba >> 10 & 0x003E) | (rgba >> 7 & 1);
    /* Draws already recorded must reach the GPU before the fill engine touches the target. */
    submit_commands();
    const bool both_vram = is_vram(t->color) && (!clear_depth || !t->depth || is_vram(t->depth));
    if (clear_depth && t->depth) {
        u32 dbpp = depth_bytes_per_pixel(t->depth_fmt);
        u32 *d0 = (u32 *)t->depth, *d1 = (u32 *)((u8 *)t->depth + pixels * dbpp);
        u32 dval = t->depth_fmt == GPU_RB_DEPTH16 ? ((depth24 >> 8) & 0xFFFFu) : (depth24 & 0xFFFFFFu);
        if (both_vram || g_fcram_fill) {
            queue_reserve(1);
            QUEUE_SUBMIT(GX_DOMAIN_PSC, GX_MemoryFill(c0, rgba, c1, fill_control(cbpp), d0, dval, d1, fill_control(dbpp)));
        } else {
            fill_any(c0, pixels * cbpp, rgba, cbpp);
            fill_any(d0, pixels * dbpp, dval, dbpp);
        }
    } else if (!is_vram(t->color) && !g_fcram_fill && g_fill_scratch &&
               (t->color_fmt == GPU_RB_RGBA8 || t->color_fmt == GPU_RB_RGBA5551) && !pica_noclrdraw) {
        extern void video_clear_draw(const PicaTarget *t, u32 rgba);
        video_clear_draw(t, rgba8); /* recorded into the command list: in order with the draws */
    } else {
        fill_any(c0, pixels * cbpp, rgba, cbpp);
    }
}

/* GPU copy of bytes (a multiple of 16) from src to dst, queued after everything submitted so
 * far. VRAM must be written this way: a CPU store to VRAM is a data abort on hardware
 * (Azahar allows it). */
void pica_copy(void *dst, const void *src, u32 bytes)
{
    PICA_CHECK(!bytes || (bytes & 15) || ((u32)dst & 7) || ((u32)src & 7), "copy %p <- %p bytes %lu", dst, src, (unsigned long)bytes);
    pica_cache_flush(src, bytes);
    submit_commands();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)src, 0, (u32 *)dst, 0, bytes, GX_TRANSFER_RAW_COPY(1)));
}

void pica_copy_from_vram(void *dst, const void *src, u32 bytes)
{
    PICA_CHECK(!bytes || (bytes & 15) || ((u32)dst & 7) || ((u32)src & 7), "copy %p <- %p bytes %lu", dst, src, (unsigned long)bytes);
    submit_commands();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)src, 0, (u32 *)dst, 0, bytes, GX_TRANSFER_RAW_COPY(1)));
}

/* GPU copy of bytes from contiguous src into dst, run16 * 16 bytes at a time with gap16 * 16
 * bytes skipped in dst after each run; queued after everything submitted so far */
void pica_copy_gap(void *dst, const void *src, u32 bytes, u32 run16, u32 gap16)
{
    PICA_CHECK(!bytes || (bytes & 15) || !run16 || (bytes / 16) % run16, "copy_gap bytes %lu run16 %lu gap16 %lu", (unsigned long)bytes, (unsigned long)run16, (unsigned long)gap16);
    submit_commands();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)src, GX_BUFFER_DIM(run16, 0), (u32 *)dst, GX_BUFFER_DIM(run16, gap16), bytes,
                   GX_TRANSFER_RAW_COPY(1)));
}

void pica_copy_rect(void *dst, const void *src, u32 bytes, u32 run16, u32 in_gap16, u32 out_gap16)
{
    PICA_CHECK(!bytes || (bytes & 15) || !run16 || (bytes / 16) % run16, "copy_rect bytes %lu run16 %lu gaps %lu %lu", (unsigned long)bytes, (unsigned long)run16, (unsigned long)in_gap16, (unsigned long)out_gap16);
    submit_commands();
    queue_reserve(1);
    QUEUE_SUBMIT(GX_DOMAIN_PPF, GX_TextureCopy((u32 *)src, GX_BUFFER_DIM(run16, in_gap16), (u32 *)dst, GX_BUFFER_DIM(run16, out_gap16), bytes,
                   GX_TRANSFER_RAW_COPY(1)));
}

void pica_fill_zero(void *p, u32 bytes)
{
    submit_commands();
    fill_any(p, bytes, 0, 4);
}

void pica_clear_depth(const PicaTarget *t, u32 depth24)
{
    if (!t->depth)
        return;
    u32 pixels = (u32)t->width * t->height;
    u32 dbpp = depth_bytes_per_pixel(t->depth_fmt);
    u32 *d0 = (u32 *)t->depth, *d1 = (u32 *)((u8 *)t->depth + pixels * dbpp);

    (void)d1;
    submit_commands();
    u32 dval = t->depth_fmt == GPU_RB_DEPTH16 ? ((depth24 >> 8) & 0xFFFFu) : (depth24 & 0xFFFFFFu);
    fill_any(d0, pixels * dbpp, dval, dbpp);
}

/* ---- matrices ---------------------------------------------------------------------------- */

void pica_mtx_ortho(float m[4][4], float l, float r, float b, float t, float n, float f)
{
    memset(m, 0, sizeof(float) * 16);
    /* PICA clip-space depth range is [-1, 0]. */
    m[0][0] = 2.0f / (r - l);
    m[0][3] = (l + r) / (l - r);
    m[1][1] = 2.0f / (t - b);
    m[1][3] = (b + t) / (b - t);
    m[2][2] = 1.0f / (n - f);
    m[2][3] = 0.5f * (n + f) / (n - f) - 0.5f;
    m[3][3] = 1.0f;
}

void pica_mtx_ortho_tilt(float m[4][4], float l, float r, float b, float t, float n, float f)
{
    memset(m, 0, sizeof(float) * 16);
    m[0][1] = 2.0f / (t - b);
    m[0][3] = (b + t) / (b - t);
    m[1][0] = 2.0f / (l - r);
    m[1][3] = (l + r) / (r - l);
    m[2][2] = 1.0f / (n - f);
    m[2][3] = 0.5f * (n + f) / (n - f) - 0.5f;
    m[3][3] = 1.0f;
}
