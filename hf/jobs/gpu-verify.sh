#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# bankML on a rented GPU: runs inside a Hugging Face Job (ubuntu:24.04, as root), started by tools/hf_gpu_job.py.
#
# It finds the card and the driver's Vulkan pieces, builds bankML from GitHub at $BANKML_REF, and runs
# `bankml gpu --verify` (every kernel bit-exact against the CPU's on this card) and the on-card tests. It prints
# everything it finds, so a run that cannot reach Vulkan still says why. Exit code: the verify's (0 verified,
# 2 a kernel differs), 3 no usable GPU, 4 the build failed, 5 the setup failed. Nothing is uploaded from here.
set -u
REF=${BANKML_REF:-main}
say() { printf '\n== %s\n' "$*"; }

say "bankML GPU verify on a rented card · ref $REF · $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "NVIDIA_DRIVER_CAPABILITIES=${NVIDIA_DRIVER_CAPABILITIES:-unset} · $(nproc) CPU threads · $(uname -r)"
say "the card (nvidia-smi)"
nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv 2>&1 || echo "nvidia-smi: not available"

say "setup"
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq >/dev/null && apt-get install -y -qq --no-install-recommends ca-certificates curl git build-essential \
  libvulkan1 vulkan-tools >/dev/null || { echo "apt-get failed"; exit 5; }
echo "installed: the Vulkan loader, vulkan-tools, a C toolchain"

say "the driver's Vulkan pieces in this container"
for l in libGLX_nvidia.so.0 libnvidia-glvkspirv.so libnvidia-gpucomp.so libnvidia-glcore.so libEGL_nvidia.so.0; do
  p=$(ldconfig -p | grep -m1 " $l" | awk '{print $NF}'); echo "$l: ${p:-missing}"
done
icd=$(ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json 2>/dev/null | head -1)
if [ -z "$icd" ] && ldconfig -p | grep -q " libGLX_nvidia.so.0"; then
  # the toolkit mounted the driver but not its ICD file: the loader needs one to find it
  mkdir -p /usr/share/vulkan/icd.d
  printf '{"file_format_version": "1.0.1", "ICD": {"library_path": "libGLX_nvidia.so.0", "api_version": "1.3.0"}}\n' \
    > /usr/share/vulkan/icd.d/nvidia_icd.json
  echo "nvidia_icd.json: written (the driver was mounted without it)"
else
  [ -n "$icd" ] && echo "nvidia_icd.json: $icd" ||
    echo "nvidia_icd.json: missing, and the driver's Vulkan library is not mounted (NVIDIA_DRIVER_CAPABILITIES needs graphics)"
fi
say "vulkaninfo --summary"
vulkaninfo --summary 2>&1 | sed -n '/^Devices:/,$p' | head -40

say "build bankML ($REF)"
curl -fsSL https://sh.rustup.rs | sh -s -- -y -q --profile minimal --default-toolchain none >/dev/null 2>&1 || { echo "rustup failed"; exit 5; }
. "$HOME/.cargo/env"
git clone -q --depth 1 --branch "$REF" https://github.com/cryptoAGI/bankml /bankml || { echo "git clone failed"; exit 5; }
cd /bankml && echo "commit $(git rev-parse HEAD)"
cargo build --release -q 2>&1 | tail -5
[ -x target/release/bankml ] || { echo "build failed"; exit 4; }
./target/release/bankml --version 2>/dev/null || true

say "bankml gpu"
./target/release/bankml gpu
say "bankml gpu --vendors (what was expected)"
./target/release/bankml gpu --vendors | sed -n '/^NVIDIA/,/^$/p'
say "bankml gpu --verify"
./target/release/bankml gpu --verify
rc=$?
if ./target/release/bankml gpu --verify | grep -q "no usable GPU found"; then rc=3; fi
say "the on-card tests (cargo test --release gpu -- --ignored)"
# --nocapture: a test with no card prints "skipped" and still counts as passed, so the skip must show in the record
cargo test --release -q gpu -- --ignored --nocapture 2>&1 | grep -E "^test result: [a-zA-Z]+\. [1-9]|FAILED|panicked|skipped" | head
say "done: verify exit $rc"
exit $rc
