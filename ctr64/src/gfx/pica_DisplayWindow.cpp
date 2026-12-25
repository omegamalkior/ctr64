/* GLideN64 DisplayWindow for the 3DS: a fixed 400x240 window on the top screen. The PICA
 * backend owns the window buffer; swapping presents it (see pica_ContextImpl.cpp). */

#include <cstdlib>
#include <cstring>

#include <DisplayWindow.h>
#include <Graphics/Context.h>

#include "pica_ContextImpl.h"
extern "C" unsigned video_width(void);
extern "C" int ctr64_bottom_game_applied(void);

class DisplayWindowCtr : public DisplayWindow {
public:
    DisplayWindowCtr() {}

private:
    bool _start() override
    {
        m_bFullscreen = true;
#if defined(CTR64_RA)
        /* RetroArch core: the window is the N64 image (4:3); RetroArch scales it */
        m_screenWidth = m_width = 320;
        m_screenHeight = m_height = 240;
        ctr64UpdateLayout(320);
#else
        m_screenWidth = m_width = video_width();
        m_screenHeight = m_height = 240;
        ctr64UpdateLayout(ctr64_bottom_game_applied() ? 320 : video_width());
#endif
        return true;
    }
    void _stop() override {}
    void _restart() override {}
    void _swapBuffers() override { pica::presentWindow(); }
    void _saveScreenshot() override {}
    void _saveBufferContent(graphics::ObjectHandle, CachedTexture *) override {}
    bool _resizeWindow() override { return true; }
    void _changeWindow() override {}
    void _readScreen(void **_pDest, long *_pWidth, long *_pHeight) override
    {
        *_pWidth = m_width;
        *_pHeight = m_height;
        *_pDest = calloc(m_width * m_height, 3);
    }
    void _readScreen2(void *_dest, int *_width, int *_height, int) override
    {
        if (!_width || !_height)
            return;
        *_width = m_screenWidth;
        *_height = m_screenHeight;
        if (_dest)
            memset(_dest, 0, m_screenWidth * m_screenHeight * 3);
    }
    graphics::ObjectHandle _getDefaultFramebuffer() override { return graphics::ObjectHandle::null; }
};

DisplayWindow &DisplayWindow::get()
{
    static DisplayWindowCtr video;
    return video;
}

#include <Config.h>
#include <FrameBuffer.h>
#include <gSP.h>
#include <gDP.h>
extern int g_ctr64AspectApplied;
extern "C" void ctr64_preview_aspect(int, int);
extern "C" void ctr64_refresh_video(int aspect)
{
    static const unsigned modes[] = {Config::a43, Config::aStretch, Config::aAdjust43};
    if (aspect < 0 || aspect > 2) return;
    if (ctr64_bottom_game_applied()) aspect = 0;
    const int oldAspect = g_ctr64AspectApplied;
    config.frameBufferEmulation.aspect = modes[aspect];
    g_ctr64AspectApplied = aspect;
    dwnd().ctr64UpdateLayout(ctr64_bottom_game_applied() ? 320 : video_width());
    gSP.changed |= CHANGED_VIEWPORT | CHANGED_MATRIX;
    gDP.changed |= CHANGED_SCISSOR;
    frameBufferList().ctr64RefreshLayout();
    ctr64_preview_aspect(oldAspect, aspect);
}
