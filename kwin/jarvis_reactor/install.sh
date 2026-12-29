#!/usr/bin/env bash
# Install the Jarvis native KWin reactor effect.
#
# KWin 6.8 loads native C++ effects as Qt/KPluginFactory plugins from
# <qt plugin dir>/kwin/effects/plugins. It does not use a KPackage
# contents/code tree. The old ~/.local/share/kwin/effects/jarvis-reactor
# package is a script/declarative-effect package and is intentionally removed.
#
# Usage:
#   bash kwin/jarvis_reactor/install.sh [build-dir]
#
# Environment:
#   JARVIS_KWIN_ALLOW_MANUAL_FALLBACK=1  build the diagnostics-only manual
#                                       module if the full KWin/ECM build fails
#   JARVIS_KWIN_SKIP_METADATA_CHECK=1    skip the .note.qt.metadata check
#   JARVIS_KWIN_SYSTEM_INSTALL=1         install into the system Qt plugin dir
#   JARVIS_KWIN_SYSTEM_PLUGIN_DIR=DIR    override the system plugin dir (tests)
#   JARVIS_KWIN_USER_PLUGIN_DIR=DIR      override the default user plugin dir (tests)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD_DIR="${1:-$ROOT/build/jarvis_reactor}"
DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
PLUGIN_ID="jarvis-reactor"
ENABLED_KEY="${PLUGIN_ID}Enabled"
ALLOW_MANUAL="${JARVIS_KWIN_ALLOW_MANUAL_FALLBACK:-0}"
SKIP_METADATA_CHECK="${JARVIS_KWIN_SKIP_METADATA_CHECK:-0}"
SYSTEM_INSTALL="${JARVIS_KWIN_SYSTEM_INSTALL:-0}"
SYSTEM_PLUGIN_DIR_OVERRIDE="${JARVIS_KWIN_SYSTEM_PLUGIN_DIR:-}"
USER_PLUGIN_DIR_OVERRIDE="${JARVIS_KWIN_USER_PLUGIN_DIR:-}"

# Choose the actual install target. A system install avoids user copies that
# KWin might not scan; otherwise prefer a Qt plugin root that KWin/Qt will scan
# (the first QT_PLUGIN_PATH entry), and fall back to the KWin user path.
SYSTEM_PLUGIN_DIR=""
if [ "$SYSTEM_INSTALL" = "1" ] || [ "$(id -u)" = "0" ]; then
    SYSTEM_PLUGIN_DIR="${SYSTEM_PLUGIN_DIR_OVERRIDE:-/usr/lib/qt6/plugins/kwin/effects/plugins}"
    if [ -z "$SYSTEM_PLUGIN_DIR_OVERRIDE" ] && command -v qtpaths6 >/dev/null 2>&1; then
        QT_PLUGIN_DIR="$(qtpaths6 --plugin-dir 2>/dev/null || true)"
        if [ -n "$QT_PLUGIN_DIR" ]; then
            SYSTEM_PLUGIN_DIR="$QT_PLUGIN_DIR/kwin/effects/plugins"
        fi
    fi
fi

if [ -n "$SYSTEM_PLUGIN_DIR" ]; then
    INSTALL_DIRS=("$SYSTEM_PLUGIN_DIR")
elif [ -n "$USER_PLUGIN_DIR_OVERRIDE" ]; then
    INSTALL_DIRS=("$USER_PLUGIN_DIR_OVERRIDE")
elif [ -n "${QT_PLUGIN_PATH:-}" ]; then
    FIRST_QT_PLUGIN_ROOT="${QT_PLUGIN_PATH%%:*}"
    INSTALL_DIRS=("$FIRST_QT_PLUGIN_ROOT/kwin/effects/plugins")
else
    INSTALL_DIRS=("$DATA_HOME/kwin/effects/plugins")
fi

echo "==> Building native KWin effect"
BUILD_ARGS=(-S "$ROOT/kwin/jarvis_reactor" -B "$BUILD_DIR"
            -DCMAKE_BUILD_TYPE=Release)
if [ "$ALLOW_MANUAL" = "1" ]; then
    BUILD_ARGS+=(-DJARVIS_KWIN_FORCE_MANUAL=ON)
fi

build_ok=0
if cmake "${BUILD_ARGS[@]}" && cmake --build "$BUILD_DIR" --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}"; then
    build_ok=1
elif [ "$ALLOW_MANUAL" = "1" ]; then
    echo "==> Full build failed; retrying with the minimal manual fallback" >&2
    cmake -S "$ROOT/kwin/jarvis_reactor" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release -DJARVIS_KWIN_FORCE_MANUAL=ON && \
        cmake --build "$BUILD_DIR" --parallel "${JOBS:-$(nproc 2>/dev/null || echo 2)}" && build_ok=1
fi

if [ "$build_ok" != "1" ]; then
    echo "ERROR: build failed." >&2
    echo "The full build needs the KWin/ECM/Qt/KF6 development packages and a" >&2
    echo "moc that understands KWIN_EFFECT_FACTORY's embedded metadata." >&2
    echo "Build on the target KWin/ECM toolchain, or set" >&2
    echo "JARVIS_KWIN_ALLOW_MANUAL_FALLBACK=1 (the manual module lacks the" >&2
    echo "embedded .note.qt.metadata and factory; KWin will report" >&2
    echo "'Did not get KPluginFactory')." >&2
    exit 1
fi

# --- Artifact selection -------------------------------------------------------
# CMake may leave stale artifacts from previous build layouts, e.g.
# build/.../lib/kwin/effects/plugins/jarvis_reactor_effect.so. A blind
# "find ... | head -n 1" can pick that stale, unloadable file. Instead,
# consider only the exact plugin filename jarvis-reactor.so and require the
# embedded Qt metadata and factory symbols before selecting one.
PLUGIN_NAME="jarvis-reactor.so"

mapfile -t PLUGIN_CANDIDATES < <(find "$BUILD_DIR" -type f -name "$PLUGIN_NAME" -print 2>/dev/null || true)

if [ "${#PLUGIN_CANDIDATES[@]}" -eq 0 ]; then
    echo "ERROR: no $PLUGIN_NAME found under $BUILD_DIR." >&2
    echo "Build artifacts found:" >&2
    find "$BUILD_DIR" -type f -name '*.so' -print >&2 || true
    echo "Rebuild with the full KWin/ECM plugin configuration." >&2
    exit 1
fi

VALID_CANDIDATES=()
INVALID_CANDIDATES=()
for candidate in "${PLUGIN_CANDIDATES[@]}"; do
    valid=1
    readelf_output="$(readelf -S "$candidate" 2>/dev/null || true)"
    nm_output="$(nm -D "$candidate" 2>/dev/null || true)"
    nm_demangled_output="$(nm -D -C "$candidate" 2>/dev/null || true)"

    if ! grep -q '\.note\.qt\.metadata' <<< "$readelf_output"; then
        valid=0
    fi
    if ! grep -q 'qt_plugin_query_metadata_v2' <<< "$nm_output"; then
        valid=0
    fi
    if ! grep -qE 'jarvis_reactor_effect_factory.*createEffect' <<< "$nm_demangled_output"; then
        valid=0
    fi
    if [ "$valid" -eq 1 ]; then
        VALID_CANDIDATES+=("$candidate")
    else
        INVALID_CANDIDATES+=("$candidate")
    fi
done

if [ "${#VALID_CANDIDATES[@]}" -eq 0 ]; then
    echo "ERROR: no loadable $PLUGIN_NAME found under $BUILD_DIR." >&2
    echo "Candidates:" >&2
    for candidate in "${PLUGIN_CANDIDATES[@]}"; do
        echo "  $candidate" >&2
        readelf_output="$(readelf -S "$candidate" 2>/dev/null || true)"
        nm_output="$(nm -D "$candidate" 2>/dev/null || true)"
        nm_demangled_output="$(nm -D -C "$candidate" 2>/dev/null || true)"

        if ! grep -q '\.note\.qt\.metadata' <<< "$readelf_output"; then
            echo "    missing .note.qt.metadata" >&2
        fi
        if ! grep -q 'qt_plugin_query_metadata_v2' <<< "$nm_output"; then
            echo "    missing qt_plugin_query_metadata_v2" >&2
        fi
        if ! grep -qE 'jarvis_reactor_effect_factory.*createEffect' <<< "$nm_demangled_output"; then
            echo "    missing jarvis_reactor_effect_factory::createEffect" >&2
        fi
    done
    echo "Build with the full KWin/ECM configuration (not the manual fallback)." >&2
    exit 1
fi

if [ "${#VALID_CANDIDATES[@]}" -gt 1 ]; then
    echo "ERROR: multiple loadable $PLUGIN_NAME candidates found; refusing to" >&2
    echo "guess which one to install:" >&2
    for candidate in "${VALID_CANDIDATES[@]}"; do
        echo "  $candidate" >&2
    done
    echo "Clean the build directory or pass a build directory containing one" >&2
    echo "plugin, then rebuild." >&2
    exit 1
fi

SO="${VALID_CANDIDATES[0]}"

echo "==> Selected native plugin: $SO"

# Final guard: the selected plugin must carry embedded Qt metadata.
if [ "$SKIP_METADATA_CHECK" != "1" ] && command -v readelf >/dev/null 2>&1; then
    readelf_output="$(readelf -S "$SO" 2>/dev/null || true)"
    if ! grep -q '\.note\.qt\.metadata' <<< "$readelf_output"; then
        echo "ERROR: plugin lacks embedded Qt plugin metadata (.note.qt.metadata)." >&2
        echo "KWin will not load the factory. Rebuild with the full KWin/ECM" >&2
        echo "plugin build (or set JARVIS_KWIN_SKIP_METADATA_CHECK=1 only for" >&2
        echo "diagnostics)." >&2
        exit 1
    fi
fi
if [ "$SKIP_METADATA_CHECK" != "1" ] && command -v nm >/dev/null 2>&1; then
    nm_output="$(nm -D "$SO" 2>/dev/null || true)"
    nm_demangled_output="$(nm -D -C "$SO" 2>/dev/null || true)"
    if ! grep -q 'qt_plugin_query_metadata_v2' <<< "$nm_output"; then
        echo "ERROR: plugin lacks qt_plugin_query_metadata_v2." >&2
        echo "KWin will not load the factory. Rebuild with the full KWin/ECM" >&2
        echo "plugin build." >&2
        exit 1
    fi
    if ! grep -qE 'jarvis_reactor_effect_factory.*createEffect' <<< "$nm_demangled_output"; then
        echo "ERROR: plugin lacks the jarvis_reactor_effect_factory createEffect" >&2
        echo "symbol. KWin will not load the effect. Rebuild with the full" >&2
        echo "KWin/ECM plugin build." >&2
        exit 1
    fi
fi

# Remove the old KPackage/script registration and stale Jarvis plugin copies.
rm -rf "$DATA_HOME/kwin/effects/jarvis-reactor" "$DATA_HOME/kwin/packages/jarvis-reactor"
for d in \
    "$DATA_HOME/kwin/effects/plugins" \
    "$DATA_HOME/qtplugins/kwin/effects/plugins"; do
    rm -f "$d/jarvis-reactor.so" "$d/jarvis_reactor_effect.so" \
          "$d/libjarvis_reactor_effect.so" "$d/metadata.json"
done
if [ -n "$SYSTEM_PLUGIN_DIR" ]; then
    rm -f "$SYSTEM_PLUGIN_DIR/jarvis-reactor.so" \
          "$SYSTEM_PLUGIN_DIR/jarvis_reactor_effect.so" \
          "$SYSTEM_PLUGIN_DIR/libjarvis_reactor_effect.so" \
          "$SYSTEM_PLUGIN_DIR/metadata.json"
fi

for d in "${INSTALL_DIRS[@]}"; do
    mkdir -p "$d"
    install -m 0755 "$SO" "$d/jarvis-reactor.so"
done

if [ "$ALLOW_MANUAL" = "1" ]; then
    # Manual fallback: the embedded metadata is not guaranteed, so provide a
    # KPlugin metadata file without any KPackage/script fields. The manual
    # module itself still has no embedded factory metadata and is not
    # KWin-loadable; this file is diagnostics/reference only.
    META="$BUILD_DIR/jarvis_reactor_plugin_metadata.json"
    python3 - "$ROOT/kwin/jarvis_reactor/metadata.json" "$META" <<'PY'
import json, sys
src, dst = sys.argv[1], sys.argv[2]
data = json.load(open(src, encoding="utf-8"))
data.pop("KPackageStructure", None)
data.pop("X-Plasma-API", None)
data.setdefault("KPlugin", {})["Id"] = "jarvis-reactor"
with open(dst, "w", encoding="utf-8") as fh:
    json.dump(data, fh, indent=2, ensure_ascii=False)
    fh.write("\n")
PY
    for d in "${INSTALL_DIRS[@]}"; do
        install -m 0644 "$META" "$d/metadata.json"
    done
    echo "==> Manual fallback: installed metadata.json alongside the plugin" >&2
fi

if command -v kwriteconfig6 >/dev/null 2>&1; then
    # KWin 6.8 reads "<plugin-id>Enabled" from the [Plugins] group, not the
    # bare plugin id. Using the bare key leaves the effect disabled.
    kwriteconfig6 --file kwinrc --group Plugins --key "$ENABLED_KEY" true
    echo "==> Enabled ${PLUGIN_ID} (key $ENABLED_KEY) in ~/.config/kwinrc"
else
    echo "==> kwriteconfig6 not found; enable '$PLUGIN_ID' manually in"
    echo "    System Settings > Window Management > KWin > Effects, or add"
    echo "    [Plugins] / $ENABLED_KEY=true to ~/.config/kwinrc."
fi

echo
echo "Installed native plugin in:"
printf '  %s\n' "${INSTALL_DIRS[@]}"
echo "Removed old KPackage registration: $DATA_HOME/kwin/effects/jarvis-reactor"
echo
echo "Log out/in (or restart KWin) so KWin rescans the plugin path."
echo "Verify with: kreadconfig6 --file kwinrc --group Plugins --key $ENABLED_KEY"
echo "Check KWin's log for 'Failed to load ... effect' / 'Did not get KPluginFactory'."
echo
if [ -n "$SYSTEM_PLUGIN_DIR" ]; then
    echo "System Qt plugin directory: $SYSTEM_PLUGIN_DIR"
else
    echo "Note: KWin reads native plugins from Qt's plugin path. This user install"
    echo "is loaded only when the plugin's Qt plugin root is in QT_PLUGIN_PATH"
    echo "(or is a default Qt plugin path). For a loadable user install, either"
    echo "install system-wide with sudo, or add the root to QT_PLUGIN_PATH before"
    echo "KWin starts. For the default path above the root is:"
    echo "  QT_PLUGIN_PATH=\"$DATA_HOME\""
    echo "For a custom JARVIS_KWIN_USER_PLUGIN_DIR, its kwin/effects/plugins parent"
    echo "is the root to add instead."
fi