#!/bin/bash

# Test script for the Jarvis Desktop App

# Parse arguments
VOICE_DEBUG=0
for arg in "$@"; do
    case $arg in
        --voice-debug)
            VOICE_DEBUG=1
            shift
            ;;
    esac
done

# Navigate to project root first
cd "$(dirname "$0")/.." || exit

echo "🔧 Testing Jarvis Desktop App locally..."
if [ "$VOICE_DEBUG" = "1" ]; then
    echo "   📋 Voice debug: ENABLED"
fi
echo ""

# Find a suitable Python (3.11+)
PYTHON_VERSION_CHECK='import sys; raise SystemExit(sys.version_info < (3, 11))'
# Check both PATH and common install locations (homebrew, deadsnakes, etc.)
PYTHON=""
SEARCH_PATHS=(
    ""                          # PATH lookup
    "/opt/homebrew/bin/"        # macOS Homebrew (Apple Silicon)
    "/usr/local/bin/"           # macOS Homebrew (Intel) / Linux manual installs
)
for candidate in python3.12 python3.11 python3; do
    for prefix in "${SEARCH_PATHS[@]}"; do
        if [ -x "${prefix}${candidate}" ] 2>/dev/null || command -v "${prefix}${candidate}" &>/dev/null; then
            if "${prefix}${candidate}" -c "$PYTHON_VERSION_CHECK" >/dev/null 2>&1; then
                PYTHON="${prefix}${candidate}"
                break 2
            fi
        fi
    done
done
if [ -z "$PYTHON" ]; then
    echo "⚠️  Python 3.11+ is required. Install a supported Python before starting Jarvis."
    exit 1
fi

# Set up / activate virtual environment
if [ ! -d .venv ]; then
    echo "📦 Creating virtual environment..."
    "$PYTHON" -m venv .venv
fi
source .venv/bin/activate

# Check Python version
echo "📋 Checking Python version..."
python --version
if ! python -c "$PYTHON_VERSION_CHECK"; then
    echo "⚠️  Python 3.11+ is required. Found $(python --version)."
    echo "   Recreating .venv with $PYTHON..."
    deactivate 2>/dev/null
    rm -rf .venv
    "$PYTHON" -m venv .venv
    source .venv/bin/activate
    echo "   Now using: $(python --version)"
fi
echo ""

# Install dependencies only when needed (core + GUI).
STAMP=".venv/.deps_installed_desktop"
NEED_INSTALL=0
if [ ! -f "$STAMP" ]; then
  NEED_INSTALL=1
else
  FP="$(sha256sum requirements-core.txt requirements-gui.txt 2>/dev/null | cut -d' ' -f1 | tr -d '\n')$(sha256sum requirements-stt.txt requirements-tts.txt 2>/dev/null | cut -d' ' -f1 | tr -d '\n')"
  if [ "$(cat "$STAMP" 2>/dev/null)" != "$FP" ]; then
    NEED_INSTALL=1
  fi
fi
if [ "$NEED_INSTALL" = "1" ]; then
  echo "📦 Installing dependencies..."
  pip install -q -r requirements-core.txt
  pip install -q -r requirements-gui.txt
  FP="$(sha256sum requirements-core.txt requirements-gui.txt 2>/dev/null | cut -d' ' -f1 | tr -d '\n')$(sha256sum requirements-stt.txt requirements-tts.txt 2>/dev/null | cut -d' ' -f1 | tr -d '\n')"
  echo "$FP" > "$STAMP"
  echo ""
fi

# Generate icons
echo "🎨 Generating icons..."
python src/desktop_app/desktop_assets/generate_icons.py
echo ""

# Run the desktop app
echo "🚀 Starting desktop app..."
echo "   Click the system tray icon to open menu"
echo "   Select 'Start Listening' from menu to begin"
echo "   Or press Ctrl+C to quit"
echo ""

# Set PYTHONPATH to include src directory (already at project root)
export PYTHONPATH="$(pwd)/src:$PYTHONPATH"

# Build the Wayland layer-shell helper if needed (KDE Wayland HUD).
# The helper is a small native library; if it is missing the HUD overlay
# refuses to show an ordinary window and stays invisible.
HELPER="build/layershell_helper/libjarvis_layershell.so"
if [ ! -f "$HELPER" ]; then
    if [ -x tools/layershell_helper/build.sh ]; then
        echo "🔧 Building Wayland layer-shell helper..."
        if bash tools/layershell_helper/build.sh >/tmp/jarvis_layershell_build.log 2>&1; then
            echo "   ✅ Helper built: $HELPER"
        else
            echo "   ⚠️  Helper build failed; HUD will stay hidden on Wayland."
            echo "      See /tmp/jarvis_layershell_build.log"
            echo "      Install Qt6 + LayerShellQt dev packages and retry."
            cat /tmp/jarvis_layershell_build.log | tail -5
        fi
    fi
fi
if [ -f "$HELPER" ]; then
    export JARVIS_LAYERSHELL_LIB="$(pwd)/$HELPER"
    echo "   Layer-shell helper: $HELPER"
fi

# Set voice debug environment variable if requested
if [ "$VOICE_DEBUG" = "1" ]; then
    export JARVIS_VOICE_DEBUG=1
fi

python -m desktop_app

