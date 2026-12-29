#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# Optional dependency groups (comma/space separated via env or flags).
WITH_GUI="${WITH_GUI:-0}"
WITH_STT="${WITH_STT:-0}"
WITH_TTS="${WITH_TTS:-0}"
WITH_CHATTERBOX="${WITH_CHATTERBOX:-0}"
WITH_EXTRAS="${WITH_EXTRAS:-0}"
REINSTALL="${REINSTALL:-0}"

for arg in "$@"; do
  case "$arg" in
    --with-gui) WITH_GUI=1 ;;
    --with-stt) WITH_STT=1 ;;
    --with-tts) WITH_TTS=1 ;;
    --with-chatterbox) WITH_CHATTERBOX=1 ;;
    --with-extras) WITH_EXTRAS=1 ;;
    --reinstall) REINSTALL=1 ;;
  esac
done

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate

# Only install when the venv is new or a requirements file changed.
STAMP=".venv/.deps_installed"
NEED_INSTALL=0
if [ "$REINSTALL" = "1" ] || [ ! -f "$STAMP" ]; then
  NEED_INSTALL=1
else
  # Build a fingerprint of all selected requirement files.
  FP=""
  for f in requirements-core.txt requirements-gui.txt requirements-stt.txt requirements-tts.txt requirements-chatterbox.txt requirements-extras.txt; do
    if [ -f "$f" ]; then
      FP="$FP$(sha256sum "$f" | cut -d' ' -f1)"
    fi
  done
  FP="$FP:$WITH_GUI:$WITH_STT:$WITH_TTS:$WITH_CHATTERBOX:$WITH_EXTRAS"
  if [ "$(cat "$STAMP" 2>/dev/null)" != "$FP" ]; then
    NEED_INSTALL=1
  fi
fi

if [ "$NEED_INSTALL" = "1" ]; then
  pip install -r requirements-core.txt
  [ "$WITH_GUI" = "1" ] && pip install -r requirements-gui.txt
  [ "$WITH_STT" = "1" ] && pip install -r requirements-stt.txt
  [ "$WITH_TTS" = "1" ] && pip install -r requirements-tts.txt
  [ "$WITH_CHATTERBOX" = "1" ] && pip install -r requirements-chatterbox.txt
  [ "$WITH_EXTRAS" = "1" ] && pip install -r requirements-extras.txt

  FP=""
  for f in requirements-core.txt requirements-gui.txt requirements-stt.txt requirements-tts.txt requirements-chatterbox.txt requirements-extras.txt; do
    if [ -f "$f" ]; then
      FP="$FP$(sha256sum "$f" | cut -d' ' -f1)"
    fi
  done
  FP="$FP:$WITH_GUI:$WITH_STT:$WITH_TTS:$WITH_CHATTERBOX:$WITH_EXTRAS"
  echo "$FP" > "$STAMP"
fi

export PYTHONPATH="$REPO_ROOT/src"
export JARVIS_VOICE_DEBUG=${JARVIS_VOICE_DEBUG:-0}
python -m jarvis.daemon
