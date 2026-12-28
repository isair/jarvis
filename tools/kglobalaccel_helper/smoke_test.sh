#!/usr/bin/env bash
# Standalone host smoke test for the KGlobalAccel helper.
# Run on the real KDE host (or via flatpak-spawn --host) with the session bus.
set -euo pipefail

export DBUS_SESSION_BUS_ADDRESS="${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/1000/bus}"
HERE="$(cd "$(dirname "$0")" && pwd)"
BIN="$HERE/build/jarvis_kglobalaccel_helper"
COMPONENT_PATH="/component/jarvis_kglobalaccel_helper"

if [[ ! -x "$BIN" ]]; then
  echo "ERROR: helper not built: $BIN" >&2
  echo "Build it with: bash tools/kglobalaccel_helper/build_gpp.sh" >&2
  exit 1
fi

pkill -f 'build/jarvis_kglobalaccel_helper' 2>/dev/null || true
sleep 0.5

OUT="$(mktemp)"
ERR="$(mktemp)"
cleanup() {
  if [[ -n "${PID:-}" ]]; then kill "$PID" 2>/dev/null || true; wait "$PID" 2>/dev/null || true; fi
  rm -f "$OUT" "$ERR"
}
trap cleanup EXIT

"$BIN" F9 >"$OUT" 2>"$ERR" &
PID=$!

# Wait for the ready JSON line (max 5s).
ready=0
for _ in $(seq 1 50); do
  if grep -q '"event":"ready"' "$OUT" 2>/dev/null; then ready=1; break; fi
  if ! kill -0 "$PID" 2>/dev/null; then break; fi
  sleep 0.1
done

echo "PID=$PID"
if [[ "$ready" != "1" ]]; then
  echo "STATUS=not-ready"
  echo "=== stdout ==="; cat "$OUT"
  echo "=== stderr ==="; cat "$ERR"
  exit 1
fi
echo "STATUS=ready"
echo "=== stdout (ready) ==="; grep '"event":"ready"' "$OUT"
echo "=== stderr ==="; cat "$ERR"

echo "=== component ==="
qdbus6 org.kde.kglobalaccel "$COMPONENT_PATH" org.kde.kglobalaccel.Component.uniqueName
qdbus6 --literal org.kde.kglobalaccel "$COMPONENT_PATH" org.kde.kglobalaccel.Component.shortcutNames
qdbus6 --literal org.kde.kglobalaccel "$COMPONENT_PATH" org.kde.kglobalaccel.Component.allShortcutInfos | head -5

echo "=== synthetic activation (not a physical key press) ==="
qdbus6 --literal org.kde.kglobalaccel "$COMPONENT_PATH" \
  org.kde.kglobalaccel.Component.invokeShortcut "jarvis_ptt" >/dev/null 2>&1 || true
sleep 0.5
echo "=== stdout after synthetic activation ==="
cat "$OUT"

echo "=== SIGTERM shutdown ==="
kill -TERM "$PID" 2>/dev/null || true
sleep 1
if kill -0 "$PID" 2>/dev/null; then
  echo "ERROR: helper still running after SIGTERM" >&2
  exit 1
fi
echo "STATUS=stopped"
echo "=== stderr ==="; cat "$ERR"
if qdbus6 --literal org.kde.kglobalaccel /kglobalaccel org.kde.KGlobalAccel.allComponents 2>/dev/null | grep -q 'jarvis_kglobalaccel_helper'; then
  echo "ERROR: component still registered after shutdown" >&2
  exit 1
fi
echo "COMPONENT_CLEANED_UP=yes"
