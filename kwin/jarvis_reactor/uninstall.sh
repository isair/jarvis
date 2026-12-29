#!/usr/bin/env bash
# Remove the Jarvis native KWin reactor effect for the current user.
#
# Usage:
#   bash kwin/jarvis_reactor/uninstall.sh
#
# Removes the plugin from the user/system Qt plugin paths, removes the old
# KPackage/script registration, disables the kwinrc key, and asks for a KWin
# restart/logout-login. Close Jarvis first.
set -euo pipefail

DATA_HOME="${XDG_DATA_HOME:-$HOME/.local/share}"
PLUGIN_ID="jarvis-reactor"
ENABLED_KEY="${PLUGIN_ID}Enabled"
SYSTEM_INSTALL="${JARVIS_KWIN_SYSTEM_INSTALL:-0}"
SYSTEM_PLUGIN_DIR="${JARVIS_KWIN_SYSTEM_PLUGIN_DIR:-/usr/lib/qt6/plugins/kwin/effects/plugins}"
if [ -z "${JARVIS_KWIN_SYSTEM_PLUGIN_DIR:-}" ] && command -v qtpaths6 >/dev/null 2>&1; then
    QT_PLUGIN_DIR="$(qtpaths6 --plugin-dir 2>/dev/null || true)"
    if [ -n "$QT_PLUGIN_DIR" ]; then
        SYSTEM_PLUGIN_DIR="$QT_PLUGIN_DIR/kwin/effects/plugins"
    fi
fi
PLUGIN_DIRS=(
    "$DATA_HOME/kwin/effects/plugins"
    "$DATA_HOME/qtplugins/kwin/effects/plugins"
)

for d in "${PLUGIN_DIRS[@]}"; do
    rm -f "$d/jarvis-reactor.so" "$d/jarvis_reactor_effect.so" \
          "$d/libjarvis_reactor_effect.so" "$d/metadata.json"
done

# The old KPackage/script registration from the previous install layout.
rm -rf "$DATA_HOME/kwin/effects/jarvis-reactor" "$DATA_HOME/kwin/packages/jarvis-reactor"

if [ "$SYSTEM_INSTALL" = "1" ] || [ "$(id -u)" = "0" ]; then
    rm -f "$SYSTEM_PLUGIN_DIR/jarvis-reactor.so" \
          "$SYSTEM_PLUGIN_DIR/jarvis_reactor_effect.so" \
          "$SYSTEM_PLUGIN_DIR/libjarvis_reactor_effect.so" \
          "$SYSTEM_PLUGIN_DIR/metadata.json"
else
    if [ -e "$SYSTEM_PLUGIN_DIR/jarvis-reactor.so" ] || \
       [ -e "$SYSTEM_PLUGIN_DIR/jarvis_reactor_effect.so" ]; then
        echo "NOTE: a system-wide plugin was found at $SYSTEM_PLUGIN_DIR." >&2
        echo "      Remove it with sudo, or run this uninstaller as root / with" >&2
        echo "      JARVIS_KWIN_SYSTEM_INSTALL=1." >&2
    fi
fi

if command -v kwriteconfig6 >/dev/null 2>&1; then
    kwriteconfig6 --file kwinrc --group Plugins --key "$ENABLED_KEY" false
    echo "==> Disabled ${PLUGIN_ID} (key $ENABLED_KEY) in ~/.config/kwinrc"
fi

echo "==> Removed Jarvis native plugin files and the old KPackage registration"
echo "Log out/in (or restart KWin) so KWin drops the effect."
echo "Jarvis should be closed before uninstalling."