// SPDX-FileCopyrightText: 2026 Jarvis contributors
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Optional input-region helper. Requires QtWaylandClient private headers and
// the wayland-client library. Built separately by build.sh when available.

#include <QWindow>
#include <QtGui/6.12.1/QtGui/qpa/qplatformwindow.h>
#include <wayland-client.h>
#include <QtWaylandClient/6.12.1/QtWaylandClient/private/qwaylandwindow_p.h>

extern "C" int jarvis_layer_shell_set_input_region_empty(void *qwindow_ptr)
{
    if (qwindow_ptr == nullptr) {
        return -1;
    }
    auto *window = reinterpret_cast<QWindow *>(qwindow_ptr);
    if (window == nullptr || window->handle() == nullptr) {
        return -1;
    }
    auto *waylandWindow = dynamic_cast<QtWaylandClient::QWaylandWindow *>(
        window->handle());
    if (waylandWindow == nullptr) {
        return -2;  // not a Wayland window
    }
    auto *surface = waylandWindow->surface();
    if (surface == nullptr) {
        return -3;  // surface not ready
    }
    // Per the Wayland protocol, passing NULL to wl_surface_set_input_region
    // sets an empty input region: the surface receives no pointer events.
    // This is the native click-through mechanism on Wayland.
    wl_surface_set_input_region(surface, nullptr);
    return 0;
}
