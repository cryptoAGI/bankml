#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# The WebGPU 1-bit kernel (hf/space/browseml-q1.js) against bankML's CPU kernel, bit for bit, in a real browser.
#   1. cargo writes the on-card oracle's cases with the CPU kernel's products (q1_0_vectors_for_webgpu).
#   2. A Chromium-family browser of its own (a temporary profile, headless) is started with WebGPU on.
#   3. The page testing/webgpu/q1_oracle.html runs every case on the card and compares the bits.
# Runs once on the hardware card through Vulkan and once on the browser's software renderer (SwiftShader).
# usage: testing/webgpu/q1_oracle.sh [--small]        BROWSER=brave-browser|chromium|google-chrome   needs node >= 22
set -u
cd "$(dirname "$0")/../.."
BROWSER=${BROWSER:-$(command -v brave-browser chromium chromium-browser google-chrome 2>/dev/null | head -1)}
[ -n "$BROWSER" ] || { echo "no Chromium-family browser found (set BROWSER)"; exit 2; }
WORK=$(mktemp -d) PORT=${PORT:-9333} WEB=${WEBPORT:-8794}
SMALL=; [ "${1:-}" = --small ] && SMALL=1
echo "## vectors"
BANKML_Q1_VECTORS="$WORK/q1.bin" ${SMALL:+BANKML_Q1_VECTORS_SMALL=1} cargo test --release q1_0_vectors_for_webgpu -- --ignored --nocapture 2>&1 | grep "q1 vectors" || { echo "FAILED: the vectors were not written"; exit 1; }
cp hf/space/browseml-q1.js testing/webgpu/q1_oracle.html "$WORK/"
( cd "$WORK" && exec python3 -m http.server "$WEB" --bind 127.0.0.1 >/dev/null 2>&1 ) & SERVER=$!
BPID=
stop() { [ -n "$BPID" ] && kill -- -"$BPID" 2>/dev/null; BPID=; sleep 4; }
trap 'stop; kill $SERVER 2>/dev/null; rm -rf "$WORK"' EXIT
status=0
run() {  # name, browser flags…
  local name=$1; shift
  echo "## $name"
  PORT=$((PORT + 1))   # a port of its own: the one before may not be free yet
  setsid "$BROWSER" --headless=new --no-first-run --user-data-dir="$WORK/profile-$name" --remote-debugging-port="$PORT" \
    --enable-unsafe-webgpu --ignore-gpu-blocklist "$@" about:blank >"$WORK/browser-$name.log" 2>&1 &
  BPID=$!
  node testing/webgpu/cdp.mjs "$PORT" "http://127.0.0.1:$WEB/q1_oracle.html" 900 || { status=1; echo "FAILED: $name"; }
  stop
}
run hardware --use-vulkan=native --enable-features=Vulkan --use-angle=vulkan
run software --use-webgpu-adapter=swiftshader
exit $status
