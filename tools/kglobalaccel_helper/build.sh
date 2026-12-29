#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if ! command -v cmake >/dev/null || ! command -v g++ >/dev/null; then
  echo "ERROR: cmake and g++ are required" >&2; exit 1
fi
if [ ! -d /usr/include/KF6GlobalAccel ] && [ ! -d /usr/include/KF6/GlobalAccel ]; then
  echo "ERROR: KF6::GlobalAccel headers not found." >&2
  echo "Required (Arch): kf6-kglobalaccel qt6-base cmake g++" >&2
  exit 1
fi
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
