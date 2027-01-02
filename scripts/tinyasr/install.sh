#!/bin/bash
# Install a private, versioned native runtime for this Mac.
set -euo pipefail
umask 077
assets="$(cd "$(dirname "$0")" && pwd)"
source_repo="${1:?Supply a local dkaraush/tinyasr checkout}"
rev=c2e03f26442ab2e4b9e14c3919a85eede2f86d84
root="$HOME/.jarvis/tinyasr"
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "❌ Requires Apple Silicon"; exit 1; }
mkdir -p "$root"
work="$(mktemp -d "$root/build.XXXXXXXX")"
trap 'rm -rf "$work"' EXIT
echo "🛠️  Building TinyASR for this Mac"
git -C "$source_repo" --no-replace-objects archive "$rev" Cargo.toml src LICENSE \
    models/{en-fa.tzf,en-ru-uk.tzf,tinylid.bin,silero_vad.onnx}.gz | tar -x -C "$work"
cd "$work"
cp "$assets/Cargo.lock" .
patch -p1 -s < "$assets/decoder.patch"
CARGO_TARGET_DIR="$work/target" RUSTFLAGS="-C target-cpu=native" cargo build --offline --locked --release --features c-api
clang -dynamiclib -Wl,-force_load,target/release/libtinyasr.a -o models/decoder.dylib
cp LICENSE "$assets"/{general,prefix,spectral}.json models/
if [[ -e "$root/v1" ]]; then echo "ℹ️  Version 1 already installed"; exit 0; fi
mv models "$root/v1"
echo "✅ TinyASR installed. Select TinyASR under Speech Recognition settings and restart Jarvis."
