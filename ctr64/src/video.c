#include "video.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "border.h"
#include "ctr64_shaders_shbin.h"
#include "ctru_abi.h"
#include "settings.h"

static const PicaAttrib k_layout[] = {
    {GPU_FLOAT, 3},
    {GPU_UNSIGNED_BYTE, 4},
    {GPU_FLOAT, 2},
};

static struct {
    DVLB_s *dvlb;
    shaderProgram_s prog;
    int u_proj;
    PicaTarget screen;
    float proj_screen[4][4];
} V;

static bool game_bottom;
static bool g_wide_supported = true;
static bool g_wide;
static u32 *g_scan_tex[2 * SCANDIR_COUNT]; /* [level - 1][direction] */

bool video_init(void)
{
    {   /* dev switch noclrdraw.txt: FCRAM color targets cleared by copies, not a quad (pica.c) */
        extern bool pica_noclrdraw;
        FILE *nc = fopen("sdmc:/3ds/ctr64/noclrdraw.txt", "r");
        if (nc) {
            pica_noclrdraw = true;
            fclose(nc);
        }
    }
    {   /* DEV ONLY: gputime.txt - every GX job timed alone (pica.c) */
        extern bool pica_gputime;
        FILE *gt = fopen("sdmc:/3ds/ctr64/gputime.txt", "r");
        if (gt) {
            pica_gputime = true;
            fclose(gt);
        }
    }
    extern void ctr64_time_mark(const char *what); /* main.c */
    if (!pica_init())
        return false;
    ctr64_time_mark("GPU queue ready");
    /* The top screen image is drawn once per frame: in FCRAM, so its 375 KB of VRAM bank B
     * holds part of a frame buffer instead (MK64 menus with anti-aliasing: three 2x color
     * buffers + depth + the 2D buffer fit only without it, else 1.25 MB moved per frame). */
    if (!pica_target_create_linear(&V.screen, 240, 400, GPU_RB_RGBA8) &&
        !pica_target_create(&V.screen, 240, 400, GPU_RB_RGBA8, false, VRAM_ALLOC_B))
        return false;
    V.dvlb = DVLB_ParseFile((u32 *)ctr64_shaders_shbin, ctr64_shaders_shbin_size);
    shaderProgramInit(&V.prog);
    shaderProgramSetVsh(&V.prog, ctru_dvle(V.dvlb, 0));
    V.u_proj = shaderInstanceGetUniformLocation(V.prog.vertexShader, "projection");
    pica_mtx_ortho_tilt(V.proj_screen, 0, 400, 240, 0, 0.0f, 1.0f);
    {
        u8 model = 0;
        bool ok = R_SUCCEEDED(cfguInit()) && R_SUCCEEDED(CFGU_GetSystemModel(&model));
        cfguExit();
        g_wide_supported = !ok || model != CFG_MODEL_2DS;
    }
    pica_fill_selftest();
    ctr64_time_mark("GPU fill test done");
    video_npot_selftest();
    return true;
}

bool video_wide_supported(void) { return g_wide_supported; }
bool video_is_wide(void) { return g_wide; }
unsigned video_width(void) { return g_wide ? 800 : 400; }
void video_set_wide(bool wide)
{
    wide = wide && g_wide_supported;
    g_wide = wide;
    pica_mtx_ortho_tilt(V.proj_screen, 0, (float)video_width(), 240, 0, 0.0f, 1.0f);
    pica_set_wide(wide);
}
gfxScreen_t video_lcd(void) { return game_bottom ? GFX_BOTTOM : GFX_TOP; }
int ctr64_bottom_game_applied(void) { return game_bottom; }
void video_set_game_screen(bool bottom)
{
    pica_set_output(bottom ? GFX_BOTTOM : GFX_TOP);
    game_bottom = bottom;
    if (bottom) pica_lcd_gamma(false);
    gfxSetScreenFormat(video_lcd(), GSP_BGR8_OES);
    gfxSetDoubleBuffering(video_lcd(), true);
}

void video_exit(void)
{
    for (int i = 0; i < 2 * SCANDIR_COUNT; i++) {
        if (g_scan_tex[i]) {
            linearFree(g_scan_tex[i]);
            g_scan_tex[i] = NULL;
        }
    }
    pica_set_wide(false);
    pica_exit();
    shaderProgramFree(&V.prog);
    DVLB_Free(V.dvlb);
    pica_target_destroy(&V.screen);
}

shaderProgram_s *video_program(void) { return &V.prog; }
DVLB_s *video_shader_library(void) { return V.dvlb; }
int video_projection_uniform(void) { return V.u_proj; }
const PicaTarget *video_screen(void) { return &V.screen; }

void video_use_program(const float proj[4][4])
{
    pica_bind_program(&V.prog);
    pica_uniform_matrix(V.u_proj, proj);
    pica_vertex_layout(k_layout, 3, sizeof(VideoVertex));
}

bool video_batch_begin(VideoBatch *b, int cap)
{
    b->v = pica_frame_alloc(sizeof(VideoVertex) * cap, 16);
    b->n = 0;
    b->cap = b->v ? cap : 0;
    return b->v != NULL;
}

void video_batch_vertex(VideoBatch *b, float x, float y, u32 rgb, float u, float v)
{
    if (b->n >= b->cap)
        return;
    VideoVertex *p = &b->v[b->n++];
    p->x = x;
    p->y = y;
    p->z = -0.5f;
    p->r = rgb >> 16;
    p->g = rgb >> 8;
    p->b = rgb;
    p->a = 0xFF;
    p->u = u;
    p->v = v;
}

void video_batch_quad4(VideoBatch *b, float x0, float y0, float x1, float y1, u32 tl, u32 tr, u32 bl,
                       u32 br, float u0, float v0, float u1, float v1)
{
    video_batch_vertex(b, x0, y0, tl, u0, v0);
    video_batch_vertex(b, x0, y1, bl, u0, v1);
    video_batch_vertex(b, x1, y1, br, u1, v1);
    video_batch_vertex(b, x0, y0, tl, u0, v0);
    video_batch_vertex(b, x1, y1, br, u1, v1);
    video_batch_vertex(b, x1, y0, tr, u1, v0);
}

void video_batch_quad(VideoBatch *b, float x0, float y0, float x1, float y1, u32 rgb)
{
    video_batch_quad4(b, x0, y0, x1, y1, rgb, rgb, rgb, rgb, 0, 0, 0, 0);
}

void video_batch_draw(VideoBatch *b)
{
    if (!b->n)
        return;
    pica_vertex_buffer(b->v);
    pica_draw_arrays(GPU_TRIANGLES, 0, b->n);
}

static void draw_screen_quad(const void *tex, u16 tw, u16 th, GPU_TEXCOLOR fmt, u16 w, u16 h,
                             bool top_is_t0, bool linear, float x0, float x1)
{
    PicaTev tev;
    VideoBatch b;

    pica_clear(&V.screen, pica_rgba8(0, 0, 0, 0xFF), false, 0);
    pica_bind_target(&V.screen);
    pica_viewport(0, 0, V.screen.width, V.screen.height);
    /* GLideN64 may have left any fragment state behind */
    pica_scissor(GPU_SCISSOR_DISABLE, 0, 0, 0, 0);
    pica_depth_test(false, GPU_ALWAYS, GPU_WRITE_COLOR);
    pica_depth_map(-1.0f, 0.0f);
    pica_cull(GPU_CULL_NONE);
    pica_alpha_test(false, GPU_ALWAYS, 0);
    pica_blend_off();
    video_use_program(V.proj_screen);
    if (!tex)
        return;

    GPU_TEXTURE_FILTER_PARAM f = linear ? GPU_LINEAR : GPU_NEAREST;
    pica_texture(0, tex, tw, th, fmt,
                 GPU_TEXTURE_MAG_FILTER(f) | GPU_TEXTURE_MIN_FILTER(f) |
                     GPU_TEXTURE_WRAP_S(GPU_CLAMP_TO_EDGE) | GPU_TEXTURE_WRAP_T(GPU_CLAMP_TO_EDGE));
    pica_tev_default(&tev);
    tev.src_rgb = GPU_TEVSOURCES(GPU_TEXTURE0, 0, 0);
    tev.src_alpha = GPU_TEVSOURCES(GPU_CONSTANT, 0, 0); /* opaque regardless of N64 alpha */
    tev.color = 0xFFFFFFFF;
    pica_tev(0, &tev);

    float u1 = (float)w / tw, vh = (float)h / th;
    float vt = top_is_t0 ? 0.0f : vh, vb = top_is_t0 ? vh : 0.0f;
    if (video_batch_begin(&b, 6)) {
        video_batch_quad4(&b, x0, 0, x1, 240, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0, vt, u1, vb);
        video_batch_draw(&b);
    }
}

/* A color target in FCRAM cleared by drawing: the fill engine does not reach FCRAM on hardware
 * (pica_fill_selftest), and its fallback - a chain of transfer-engine copies that reads the target
 * back as it goes - took ~6 ms per 640x480 clear (HW, MK64 with anti-aliasing: 12 ms of GPU time
 * per frame). One quad over the whole target in a constant color, no blending, no depth: the GPU
 * writes FCRAM fine while drawing. rgba as pica_rgba8. The backend sets all of its state again
 * at its next draw (applyState, setupCombiner). */
void video_clear_draw(const PicaTarget *t, u32 rgba)
{
    static const float ident[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
    PicaTev tev;
    VideoBatch b;
    pica_bind_target(t);
    pica_viewport(0, 0, t->width, t->height);
    pica_scissor(GPU_SCISSOR_DISABLE, 0, 0, 0, 0);
    pica_depth_test(false, GPU_ALWAYS, GPU_WRITE_COLOR);
    pica_depth_map(-1.0f, 0.0f);
    pica_cull(GPU_CULL_NONE);
    pica_alpha_test(false, GPU_ALWAYS, 0);
    pica_blend_off();
    video_use_program(ident);
    for (int unit = 0; unit < 3; unit++)
        pica_texture(unit, NULL, 0, 0, GPU_RGBA8, 0);
    pica_tev_default(&tev);
    tev.src_rgb = GPU_TEVSOURCES(GPU_CONSTANT, 0, 0);
    tev.src_alpha = GPU_TEVSOURCES(GPU_CONSTANT, 0, 0);
    tev.color = pica_const_color(rgba >> 24, rgba >> 16, rgba >> 8, rgba);
    pica_tev(0, &tev);
    pica_tev_default(&tev);
    for (int i = 1; i < 6; i++)
        pica_tev(i, &tev);
    if (video_batch_begin(&b, 6)) {
        video_batch_quad(&b, -1.0f, -1.0f, 1.0f, 1.0f, 0xFFFFFF);
        video_batch_draw(&b);
    }
}

/* Can the GPU sample a texture whose width is not a power of two? Frame buffer textures could
 * then be stored 640 texels wide instead of 1024 (anti-aliasing: 1.25 MB instead of 2 MB, so the
 * targets of a frame fit in VRAM). Azahar samples any width; the real PICA is checked here: a
 * 96x32 texture of distinct texels is drawn onto the screen target with nearest filtering and
 * every texel must show up, and nothing else. A wrong row pitch repeats or misses texels.
 * Dev switch nonpot.txt: off. Result in core.log (video_npot_report). */
bool video_npot_ok;
bool video_npot_h_ok;
char video_npot_report[96] = "non-power-of-two texture self-test not run";

/* One probe: a TW x TH texture of known texels (stored ALLOC_W wide, room for a pot pitch) drawn
 * over the top screen; every texel must show up, and nothing else. 1 ok, 0 not, -1 no memory. */
static int npot_probe(u32 TW, u32 TH, u32 ALLOC_W, u32 ALLOC_H)
{
    int ok = -1;
    const u32 scr_bytes = 240 * 400 * 4;
    u32 *tex = linearMemAlign(ALLOC_W * ALLOC_H * 4, 128); /* reads past TW x TH stay inside */
    u32 *scr = linearMemAlign(scr_bytes, 128);
    u8 *seen = malloc(TW * TH);
    if (!tex || !scr || !seen)
        goto done;
    memset(tex, 0, ALLOC_W * ALLOC_H * 4);
    memset(seen, 0, TW * TH);
    for (u32 y = 0; y < TH; y++)
        for (u32 x = 0; x < TW; x++) {
            u32 m = 0; /* morton order inside the 8x8 tile */
            for (int b = 0; b < 3; b++)
                m |= ((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1);
            tex[((y >> 3) * (TW >> 3) + (x >> 3)) * 64 + m] = pica_rgba8((u8)x, (u8)y, 0x80, 0xFF);
        }
    pica_cache_flush(tex, ALLOC_W * ALLOC_H * 4);
    pica_frame_begin();
    draw_screen_quad(tex, TW, TH, GPU_RGBA8, TW, TH, false, false, 0, 384);
    pica_copy_from_vram(scr, V.screen.color, scr_bytes);
    pica_clear(&V.screen, pica_rgba8(0, 0, 0, 0xFF), false, 0);
    pica_frame_end(&V.screen, GFX_TOP);
    pica_wait_idle();
    pica_cache_invalidate(scr, scr_bytes);
    u32 bad = 0, texels = 0, distinct = 0;
    const u32 black = pica_rgba8(0, 0, 0, 0xFF);
    for (u32 i = 0; i < 240 * 400; i++) {
        const u32 v = scr[i];
        if (v == black)
            continue;
        const u32 r = v >> 24, g = (v >> 16) & 0xFF, b = (v >> 8) & 0xFF, a = v & 0xFF;
        if (b != 0x80 || a != 0xFF || r >= TW || g >= TH) {
            bad++;
            continue;
        }
        texels++;
        if (!seen[g * TW + r]) {
            seen[g * TW + r] = 1;
            distinct++;
        }
    }
    /* the quad covers 384x240 pixels: each texel is seen, most pixels show one */
    ok = bad == 0 && distinct == TW * TH && texels >= 240 * 384 * 9 / 10;
done:
    free(seen);
    if (scr)
        linearFree(scr);
    if (tex)
        linearFree(tex);
    return ok;
}

/* Start-up check: can the GPU sample textures whose width (and, separately, height) is not a
 * power of two? Frame buffer textures at such widths are otherwise sampled through power-of-two
 * shadow copies, a power of two tall unless heights pass too (a New 3DS: neither passes, so PAL
 * games' 640x584 frames need 1024x1024 shadows, see ctr64_mem_prepare). Dev switch nonpot.txt:
 * both off. */
void video_npot_selftest(void)
{
    FILE *off = fopen("sdmc:/3ds/ctr64/nonpot.txt", "r");
    if (off) {
        fclose(off);
        snprintf(video_npot_report, sizeof(video_npot_report), "non-power-of-two textures: off (nonpot.txt)");
        return;
    }
    const int w = npot_probe(96, 32, 128, 32);
    const int h = npot_probe(32, 96, 32, 128);
    video_npot_ok = w > 0;
    video_npot_h_ok = h > 0;
    snprintf(video_npot_report, sizeof(video_npot_report),
             "non-power-of-two textures: widths %s, heights %s", w < 0 ? "no memory" : w ? "usable" : "not usable",
             h < 0 ? "no memory" : h ? "usable" : "not usable");
}

void video_draw_to_screen(const void *tex, u16 tw, u16 th, GPU_TEXCOLOR fmt, u16 w, u16 h,
                          bool top_is_t0, bool linear)
{
    /* 4:3 image centered on the 400x240 screen */
    draw_screen_quad(tex, tw, th, fmt, w, h, top_is_t0, linear, (video_width() - 320) / 2, (video_width() + 320) / 2);
}

#if !defined(CTR64_RA) /* RetroArch core: ra/ra_glue.c (the image goes to RetroArch) */
void video_draw_fullscreen(const void *tex, u16 tw, u16 th, GPU_TEXCOLOR fmt, u16 w, u16 h,
                           bool top_is_t0, bool linear)
{
    draw_screen_quad(tex, tw, th, fmt, w, h, top_is_t0, linear, 0, video_width());
}

extern int ctr64_aspect_applied(void);
void video_draw_borders(const PicaTarget *t)
{
    bool changed = false;
    const void *tex = border_texture(&changed);
    if (ctr64_aspect_applied() != 0) return;
    PicaTev tev;
    VideoBatch b;
    if (changed)
        pica_texture_flush_cache();
    pica_bind_target(t);
    pica_viewport(0, 0, t->width, t->height);
    pica_scissor(GPU_SCISSOR_DISABLE, 0, 0, 0, 0);
    pica_depth_test(false, GPU_ALWAYS, GPU_WRITE_COLOR);
    pica_depth_map(-1.0f, 0.0f);
    pica_cull(GPU_CULL_NONE);
    pica_alpha_test(false, GPU_ALWAYS, 0);
    pica_blend_off();
    video_use_program(V.proj_screen);
    pica_texture(0, tex, BORDER_TW, BORDER_TH, GPU_RGB565,
                 GPU_TEXTURE_MAG_FILTER(GPU_NEAREST) | GPU_TEXTURE_MIN_FILTER(GPU_NEAREST) |
                     GPU_TEXTURE_WRAP_S(GPU_CLAMP_TO_EDGE) | GPU_TEXTURE_WRAP_T(GPU_CLAMP_TO_EDGE));
    for (int unit = 1; unit < 3; unit++)
        pica_texture(unit, NULL, 0, 0, GPU_RGBA8, 0);
    pica_tev_default(&tev);
    tev.src_rgb = GPU_TEVSOURCES(tex ? GPU_TEXTURE0 : GPU_CONSTANT, 0, 0);
    tev.src_alpha = GPU_TEVSOURCES(GPU_CONSTANT, 0, 0);
    tev.color = tex ? 0xFFFFFFFF : pica_const_color(0, 0, 0, 255);
    pica_tev(0, &tev);
    pica_tev_default(&tev);
    for (int i = 1; i < 6; i++)
        pica_tev(i, &tev);
    /* memory row 0 = image row 0 is sampled at v = 1 */
    const float w = (float)video_width();
    const float side = (float)BORDER_SIDE * (w / 400.0f);
    const float u_side = (float)BORDER_SIDE / BORDER_TW, u_right = (float)BORDER_RIGHT_U / BORDER_TW;
    const float v_bot = 1.0f - 240.0f / BORDER_TH;
    if (video_batch_begin(&b, 12)) {
        video_batch_quad4(&b, 0, 0, side, 240, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0, 1.0f, u_side, v_bot);
        video_batch_quad4(&b, w - side, 0, w, 240, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, u_right, 1.0f,
                          u_right + u_side, v_bot);
        video_batch_draw(&b);
    }
}

static u32 *scanline_texture(int level, int dir)
{
    if (level < 1 || level > 2 || dir < 0 || dir >= SCANDIR_COUNT)
        return NULL;
    const int idx = (level - 1) * SCANDIR_COUNT + dir;
    if (g_scan_tex[idx])
        return g_scan_tex[idx];
    u32 *tex = linearMemAlign(8 * 8 * 4, 128);
    if (!tex)
        return NULL;
    const u8 alpha = level == 1 ? 64 : 128;
    for (u32 y = 0; y < 8; y++) {
        for (u32 x = 0; x < 8; x++) {
            /* texel (x, y) covers screen column x and row y (one texel per screen pixel) */
            const bool dark = dir == SCANDIR_HORIZONTAL ? (y & 1) : dir == SCANDIR_VERTICAL ? (x & 1) : ((x | y) & 1);
            const u32 c = dark ? pica_rgba8(0, 0, 0, alpha) : pica_rgba8(0, 0, 0, 0);
            u32 m = 0;
            for (int b = 0; b < 3; b++)
                m |= ((x >> b) & 1) << (2 * b) | ((y >> b) & 1) << (2 * b + 1);
            tex[m] = c;
        }
    }
    pica_cache_flush(tex, 8 * 8 * 4);
    pica_texture_flush_cache();
    g_scan_tex[idx] = tex;
    return tex;
}

void video_draw_scanlines(const PicaTarget *t, int level)
{
    if (level <= 0 || level > 2)
        return;
    u32 *tex = scanline_texture(level, g_settings.scanline_dir);
    if (!tex)
        return;
    PicaTev tev;
    VideoBatch b;
    pica_bind_target(t);
    pica_viewport(0, 0, t->width, t->height);
    pica_scissor(GPU_SCISSOR_DISABLE, 0, 0, 0, 0);
    pica_depth_test(false, GPU_ALWAYS, GPU_WRITE_COLOR);
    pica_depth_map(-1.0f, 0.0f);
    pica_cull(GPU_CULL_NONE);
    pica_alpha_test(false, GPU_ALWAYS, 0);
    pica_blend(GPU_BLEND_ADD, GPU_BLEND_ADD, GPU_SRC_ALPHA, GPU_ONE_MINUS_SRC_ALPHA, GPU_ZERO, GPU_ONE);
    video_use_program(V.proj_screen);
    pica_texture(0, tex, 8, 8, GPU_RGBA8,
                 GPU_TEXTURE_MAG_FILTER(GPU_NEAREST) | GPU_TEXTURE_MIN_FILTER(GPU_NEAREST) |
                     GPU_TEXTURE_WRAP_S(GPU_REPEAT) | GPU_TEXTURE_WRAP_T(GPU_REPEAT));
    for (int unit = 1; unit < 3; unit++)
        pica_texture(unit, NULL, 0, 0, GPU_RGBA8, 0);
    pica_tev_default(&tev);
    tev.src_rgb = GPU_TEVSOURCES(GPU_TEXTURE0, 0, 0);
    tev.src_alpha = GPU_TEVSOURCES(GPU_TEXTURE0, 0, 0);
    pica_tev(0, &tev);
    pica_tev_default(&tev);
    for (int i = 1; i < 6; i++)
        pica_tev(i, &tev);
    const float w = (float)video_width();
    if (video_batch_begin(&b, 6)) {
        /* the 8x8 pattern repeats every 8 screen pixels in both directions */
        video_batch_quad4(&b, 0, 0, w, 240, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0xFFFFFF, 0, 0, w / 8.0f, 30.0f);
        video_batch_draw(&b);
    }
    pica_blend_off();
}

/* Recompose the frozen window into the separate screen target; never overwrite
 * the original, so repeated paused changes always sample the same completed image. */
void video_preview_rotated(const void *tex, u16 tw, u16 th, unsigned sx, unsigned sw, unsigned dw)
{
    draw_screen_quad(NULL, 0, 0, GPU_RGBA8, 0, 0, false, true, 0, 400);
    for (int i = 0; i < 3; i++) pica_texture(i, NULL, 0, 0, GPU_RGBA8, 0);
    pica_texture(0, tex, tw, th, GPU_RGBA8,
                 GPU_TEXTURE_MAG_FILTER(GPU_LINEAR) | GPU_TEXTURE_MIN_FILTER(GPU_LINEAR) |
                 GPU_TEXTURE_WRAP_S(GPU_CLAMP_TO_EDGE) | GPU_TEXTURE_WRAP_T(GPU_CLAMP_TO_EDGE));
    PicaTev tev;
    pica_tev_default(&tev);
    tev.src_rgb = GPU_TEVSOURCES(GPU_TEXTURE0, 0, 0);
    tev.src_alpha = GPU_TEVSOURCES(GPU_CONSTANT, 0, 0);
    tev.color = 0xFFFFFFFF;
    pica_tev(0, &tev);
    pica_tev_default(&tev);
    for (int i = 1; i < 6; i++) pica_tev(i, &tev);
    VideoBatch b;
    const float x0 = (400.0f - dw) / 2, x1 = x0 + dw;
    const float u = 240.0f / tw, v0 = (float)(400 - sx) / th, v1 = (float)(400 - sx - sw) / th;
    if (video_batch_begin(&b, 6)) {
        video_batch_vertex(&b, x0, 0, 0xFFFFFF, u, v0);
        video_batch_vertex(&b, x0, 240, 0xFFFFFF, 0, v0);
        video_batch_vertex(&b, x1, 240, 0xFFFFFF, 0, v1);
        video_batch_vertex(&b, x0, 0, 0xFFFFFF, u, v0);
        video_batch_vertex(&b, x1, 240, 0xFFFFFF, 0, v1);
        video_batch_vertex(&b, x1, 0, 0xFFFFFF, u, v1);
        video_batch_draw(&b);
    }
    video_draw_borders(&V.screen);
    video_present();
}

void video_present(void)
{
    pica_frame_end(&V.screen, video_lcd());
}

void video_present_target(const PicaTarget *t)
{
    pica_frame_end(t, video_lcd());
}
#endif
