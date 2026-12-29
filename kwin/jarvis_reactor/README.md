# Jarvis native KWin reactor effect

**Linux only.** This plugin is for KDE Plasma/KWin on Linux (KWin 6.8 / Plasma
6.8, OpenGL ES 3.2). It is not intended for Windows, macOS, or other
compositors.

## What it does

The native KWin effect draws the Jarvis reactor directly in the KWin compositor.
The headless PyQt6 renderer produces the reactor frame and publishes it through
shared memory; this effect reads the frame and draws it at the configured
screen/core geometry. It creates no window, no input region and no focusable
surface, so the desktop remains click-through/focus-normal.

The effect uses the original `ReaktorCoreWidget` art from the renderer and adds
no Python rendering path of its own.

## Requirements

- Linux with KDE Plasma 6 / KWin 6.8 (the target used for this plugin is
  KWin 6.8.4 with OpenGL ES 3.2).
- Qt 6 and KWin development files to build from source.
- The Jarvis desktop app/renderer (PyQt6) running and publishing the shared
  memory frame.
- A KWin version that supports native Qt/KPluginFactory effects (the old
  KPackage/script layout is intentionally not used).

The built plugin is a native KWin Qt plugin loaded from the Qt plugin directory;
it is not a KPackage contents/code tree.

## Build and install

From the repository root:

```bash
bash kwin/jarvis_reactor/install.sh
```

The installer builds the plugin, selects exactly `jarvis-reactor.so`, validates
the embedded `.note.qt.metadata`, `qt_plugin_query_metadata_v2`, and the
demangled `jarvis_reactor_effect_factory::createEffect` symbol, and refuses to
install zero or multiple valid candidates. It installs to the user Qt plugin
directory by default; use `JARVIS_KWIN_SYSTEM_INSTALL=1` (or run as root) for a
system-wide install. It enables the effect via the `jarvis-reactorEnabled` key
in the `[Plugins]` group of `kwinrc`.

Log out/in or restart KWin so KWin rescans the plugin path. Verify with:

```bash
kreadconfig6 --file kwinrc --group Plugins --key jarvis-reactorEnabled
qdbus6 org.kde.KWin /Effects isEffectLoaded jarvis-reactor
```

Uninstall with:

```bash
bash kwin/jarvis_reactor/uninstall.sh
```

It removes the plugin, disables the effect key, and removes the old KPackage
registration.

## Transparency and rendering notes

- The renderer publishes `ARGB32_Premultiplied` frames. The effect uploads them
  and samples them with premultiplied alpha (`GL_ONE,
  GL_ONE_MINUS_SRC_ALPHA`), so transparent margins show the desktop.
- The Phase 74 texture-filter fix sets `GL_NEAREST`/`CLAMP_TO_EDGE` on the
  reactor texture before sampling. Without it, KWin's default mipmap min filter
  leaves the texture incomplete and sampling returns opaque black.
- The Jarvis renderer/widget bounds its full-frame aura/glows so the published
  frame is transparent outside the reactor/light/particle field (Phase 75).
  Keep the optional widget outer glow/edge light disabled if you require full
  transparency.
- Live KWin/Plasma verification (F9, states, fade, transparency, click-through,
  focus) is performed on the target desktop. This development container has no
  KWin session, so those live checks are not claimed here.

## Linux-only scope

This is a KWin/Plasma effect. It depends on KWin's OpenGL ES/compositor API and
Qt/KWin plugin loading, which are Linux-specific. Do not expect it to build or
run on Windows, macOS, or non-KWin compositors. For non-Linux desktops, use the
existing cross-platform overlay/widget path instead.