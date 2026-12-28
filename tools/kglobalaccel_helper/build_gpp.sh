#!/usr/bin/env bash
# Fallback direct build when CMake is unavailable. Uses host system paths.
set -euo pipefail
cd "$(dirname "$0")"
OUT="${1:-build}"
mkdir -p "$OUT"
g++ -O2 -fPIC main.cpp -o "$OUT/jarvis_kglobalaccel_helper" \
  -I/usr/include -I/usr/include/qt6 -I/usr/include/qt6/QtCore -I/usr/include/qt6/QtGui -I/usr/include/qt6/QtDBus -I/usr/include/KF6 -I/usr/include/KF6/KGlobalAccel \
  -L/usr/lib64 -L/usr/lib -lQt6Core -lQt6Gui -lQt6DBus -lKF6GlobalAccel
echo "built: $OUT/jarvis_kglobalaccel_helper"
