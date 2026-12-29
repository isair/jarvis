// SPDX-FileCopyrightText: 2026 Jarvis contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Minimal native helper that attaches a Qt QWindow to wlr-layer-shell via
// LayerShellQt and can set an empty input region for a click-through overlay.
//
// PyQt6 has no LayerShellQt binding, and LayerShellQt only configures a
// QWindow, so the overlay process passes QWindow/QScreen pointers (obtained
// with PyQt6.sip.unwrapinstance) into this library.
//
// Build (see build.sh):
//   cmake -S tools/layershell_helper -B build/layershell_helper
//   cmake --build build/layershell_helper
//
// The resulting libjarvis_layershell.so is loaded by
// desktop_app/voice_hud_wayland.py. On Wayland, if the library is missing the
// overlay exits instead of showing an ordinary window.

#include <QMargins>
#include <QScreen>
#include <QWindow>

#include <wayland-client.h>

#include <LayerShellQt/Window>

extern "C" int jarvis_layer_shell_configure(
    void *qwindow_ptr,
    void *qscreen_ptr,
    int layer,
    int anchors,
    int keyboard_interactivity,
    int exclusive_zone,
    int activate_on_show)
{
    if (qwindow_ptr == nullptr) {
        return -1;
    }
    auto *window = reinterpret_cast<QWindow *>(qwindow_ptr);
    if (window == nullptr || window->handle() == nullptr) {
        return -1;
    }

    LayerShellQt::Window *shell = LayerShellQt::Window::get(window);
    if (shell == nullptr) {
        return -2;
    }

    shell->setLayer(static_cast<LayerShellQt::Window::Layer>(layer));
    shell->setAnchors(static_cast<LayerShellQt::Window::Anchors>(anchors));
    shell->setMargins(QMargins(0, 0, 0, 0));
    shell->setExclusiveZone(exclusive_zone);
    shell->setKeyboardInteractivity(
        static_cast<LayerShellQt::Window::KeyboardInteractivity>(keyboard_interactivity));
    shell->setActivateOnShow(activate_on_show != 0);

    if (qscreen_ptr != nullptr) {
        auto *screen = reinterpret_cast<QScreen *>(qscreen_ptr);
        if (screen != nullptr) {
            shell->setScreen(screen);
        }
    }
    shell->setWantsToBeOnActiveScreen(false);
    return 0;
}
