#!/usr/bin/env bash
# Build the native LayerShellQt helper(s) used by the Wayland HUD overlay.
#
# Usage:
#   tools/layershell_helper/build.sh [build-dir]
#
# Builds:
#   build/layershell_helper/libjarvis_layershell.so          (layer-shell config)
#   build/layershell_helper/input/libjarvis_layershell.so    (empty input region / click-through)
#
# Requirements:
#   - a C++17 compiler (g++ or clang++)
#   - Qt 6 development files (Core, Gui, WaylandClient, private headers)
#   - LayerShellQt development files
#   - wayland-client development files
#
# Distribution packages:
#   Arch:    pacman -S gcc qt6-base layer-shell-qt wayland
#   Debian:  apt install g++ qt6-base-dev liblayershellqtinterface-dev libwayland-dev
#   Fedora:  dnf install gcc-c++ qt6-qtbase-devel layer-shell-qt-devel wayland-devel
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/build/layershell_helper}"
mkdir -p "$BUILD_DIR/input"

SRC="$ROOT/tools/layershell_helper/layershell_helper.cpp"
OUT="$BUILD_DIR/libjarvis_layershell.so"
INPUT_SRC="$ROOT/tools/layershell_helper/layershell_input_region.cpp"
INPUT_OUT="$BUILD_DIR/input/libjarvis_layershell.so"

CXX="${CXX:-}"
if [ -z "$CXX" ]; then
    if command -v g++ >/dev/null 2>&1; then
        CXX="$(command -v g++)"
    elif command -v clang++ >/dev/null 2>&1; then
        CXX="$(command -v clang++)"
    elif [ -x /run/host/usr/bin/g++ ]; then
        CXX="/run/host/usr/bin/g++"
    else
        echo "No C++ compiler found. Install g++ and retry." >&2
        exit 1
    fi
fi

SYSROOT_ARG=""
if [ -d /run/host/usr/lib ] && [ ! -f /usr/lib/libQt6Core.so ]; then
    SYSROOT_ARG="--sysroot=/run/host"
fi

# Include paths: prefer system, then the Flatpak host SDK used by this dev container.
INCLUDES="-I/usr/include -I/usr/include/qt6 -I/usr/include/qt6/QtCore -I/usr/include/qt6/QtGui -I/usr/include/LayerShellQt"
if [ -d /run/host/usr/include/qt6 ]; then
    QT6=/run/host/usr/include/qt6
    VER=$(basename "$(ls -d "$QT6"/QtCore/6.* 2>/dev/null | head -1)" 2>/dev/null | grep -o '[0-9][0-9.]*' | head -1)
    [ -n "$VER" ] || VER=6.12.1
    INCLUDES="-I/run/host/usr/include -I$QT6 -I$QT6/QtCore -I$QT6/QtCore/$VER -I$QT6/QtCore/$VER/QtCore -I$QT6/QtCore/$VER/QtCore/private -I$QT6/QtGui -I$QT6/QtGui/$VER -I$QT6/QtGui/$VER/QtGui -I$QT6/QtGui/$VER/QtGui/qpa -I$QT6/QtGui/$VER/QtGui/private -I$QT6/QtGui/$VER -I$QT6/QtWaylandClient/$VER -I$QT6/QtWaylandClient/$VER/QtWaylandClient -I$QT6/QtWaylandClient/$VER/QtWaylandClient/private -I$QT6/QtWaylandGlobal/$VER -I$QT6/QtWaylandGlobal/$VER/QtWaylandGlobal -I$QT6/QtWaylandGlobal/$VER/QtWaylandGlobal/private -I$QT6/QtWaylandGlobal/$VER -I/run/host/usr/include/LayerShellQt"
fi

LIBDIRS="-L/usr/lib -L/usr/lib64"
if [ -d /run/host/usr/lib ]; then
    LIBDIRS="-L/run/host/usr/lib -L/run/host/usr/lib64"
fi

$CXX -std=c++17 -shared -fPIC $SYSROOT_ARG $INCLUDES "$SRC" -o "$OUT" \
    $LIBDIRS -lQt6Core -lQt6Gui -lLayerShellQtInterface 2>&1

if [ -f "$OUT" ]; then
    echo "Built $OUT"
fi

# Input-region helper (empty wl_surface input region -> true click-through).
if [ -f "$INPUT_SRC" ]; then
    if $CXX -std=c++17 -shared -fPIC $SYSROOT_ARG $INCLUDES "$INPUT_SRC" -o "$INPUT_OUT" \
        $LIBDIRS -lQt6Core -lQt6Gui -lQt6WaylandClient -lwayland-client; then
        echo "Built $INPUT_OUT"
    else
        echo "Warning: could not build input-region helper; click-through relies" >&2
        echo "         on Qt::WindowTransparentForInput and keyboard-interactivity None." >&2
    fi
fi
