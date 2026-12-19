#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# The first tests of a video card bankML has not met (a rented NVIDIA card, a new vendor): one run, one record.
#
#   testing/gpu_rented.sh [--out FILE] [--models "STEM …"] [--threads N] [--rounds N] [--shares "0.5 0.95"] [--no-speed]
#
# Stages, each under a "## name" header with its exit code, so a run that stops early is still a record:
#   host      the machine: CPU and its flags, nvidia-smi, vulkaninfo
#   gpu       `bankml gpu`: every card found and which bankML would use
#   verify    `bankml gpu --verify`: the bit-exact kernel oracle on the card (exit 0 = the vendor's row)
#   tests     gpu_q1_0_mat_vec_bit_exact, gpu_q2_0_mat_vec_bit_exact, gpu_objects_are_released_on_drop
#   models    each model fetched from its pin's Hugging Face revision if absent, then `bankml verify`
#   oracles   llama.cpp b11192's recorded greedy answers and per-layer hashes, replayed with the card off, allowed,
#             and made to compute (BANKML_GPU_FORCE=on BANKML_GPU_LIMIT=1): the same tokens in all three, or it fails
#   speed     testing/power_study.py: tokens/s with the CPU alone, the card allowed, the card made to help; then the
#             card given larger shares of each matrix (--shares)
# Needs: the release build, .models/oracle-forward (the records), the pins in $BANKML_FORKS, curl, python3.
# It rents nothing and deletes nothing. The record goes to --out (default testing/partial/<version>-gpu-<card>.txt).
set -uo pipefail
cd "$(dirname "$0")/.."

OUT="" MODELS="Bonsai-1.7B-Q1_0 Bonsai-8B-Q1_0" THREADS=4 ROUNDS=3 SHARES="0.5 0.95" SPEED=1
while [ $# -gt 0 ]; do
  case "$1" in
    --out) OUT="$2"; shift 2;;
    --models) MODELS="$2"; shift 2;;
    --threads) THREADS="$2"; shift 2;;
    --rounds) ROUNDS="$2"; shift 2;;
    --shares) SHARES="$2"; shift 2;;
    --no-speed) SPEED=0; shift;;
    *) echo "gpu_rented.sh: unknown option $1" >&2; exit 64;;
  esac
done
BIN=target/release/bankml
[ -x "$BIN" ] || { echo "gpu_rented.sh: build first (cargo build --release)" >&2; exit 66; }
FORKS="${BANKML_FORKS:-$HOME/.local/share/bankml/forks}"
VERSION="$("$BIN" version | awk '{print $2}')"
# the card bankML selects, by name: the record is named after it, and its absence is the first finding
CARD="$(env -u BANKML_GPU "$BIN" gpu 2>/dev/null | python3 -c '
import json, sys
try:
    s = json.load(sys.stdin).get("selected") or []
    print(s[0].split(" ", 1)[1] if s else "")  # "vulkan:0 NAME" → NAME
except Exception:
    print("")')"
slug="$(printf '%s' "${CARD:-none}" | tr 'A-Z' 'a-z' | sed 's/([^)]*)//g; s/[^a-z0-9]\+/-/g; s/^-//; s/-$//')"
[ -n "$OUT" ] || OUT="testing/partial/$VERSION-gpu-$slug.txt"
mkdir -p "$(dirname "$OUT")"
exec > >(tee "$OUT") 2>&1

FAILED=()
stage() {  # stage NAME CMD…: the header, the command's output, its exit code
  local name="$1" rc=0; shift
  echo "## $name"
  "$@" || rc=$?
  echo "$name exit $rc"
  [ "$rc" = 0 ] || FAILED+=("$name")
  return "$rc"
}
ignored() {  # one #[ignore]d test by its short name, as the release gate runs it
  local name
  name="$(cargo test --release -q -- --list --ignored 2>/dev/null | sed -n "s/^\(.*::$1\): test$/\1/p")"
  [ -n "$name" ] || { echo "no test named $1"; return 1; }
  cargo test --release --locked -q -- --ignored --exact "$name" --nocapture --test-threads=1 2>&1 | grep -vE '^(running|$)|^test result: ok. 0'
  return "${PIPESTATUS[0]}"
}

echo "# bankml $VERSION: a card bankML has not met — $(date -u +%Y-%m-%dT%H:%M:%SZ); code $(git rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "# card: ${CARD:-none selected}; models: $MODELS; threads $THREADS; rounds $ROUNDS"

host() {
  grep -m1 'model name' /proc/cpuinfo; echo "cores: $(nproc); memory: $(awk '/MemTotal/ {printf "%.1f GB", $2 / 1048576}' /proc/meminfo)"
  echo "cpu flags bankML needs: $(grep -m1 '^flags' /proc/cpuinfo | tr ' ' '\n' | grep -xE 'avx2|fma|f16c|avx512f|avx512_vnni|sha_ni' | tr '\n' ' ')"
  uname -srm; . /etc/os-release 2>/dev/null && echo "$PRETTY_NAME"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,temperature.gpu --format=csv 2>&1
  else echo "nvidia-smi: not here"; fi
  if command -v vulkaninfo >/dev/null; then vulkaninfo --summary 2>&1 | grep -E 'deviceName|deviceType|driverName|driverInfo|apiVersion' ; else echo "vulkaninfo: not here"; fi
  ls /usr/share/vulkan/icd.d /etc/vulkan/icd.d 2>/dev/null | tr '\n' ' '; echo
}
stage host host

stage gpu env -u BANKML_GPU "$BIN" gpu

if [ -z "$CARD" ]; then
  echo "## verify"; echo "no usable GPU selected: nothing to verify. bankML runs on the CPU here."; echo "verify exit 2"
  FAILED+=(verify)
  VERIFIED=0
else
  VERIFIED=1
  stage verify env -u BANKML_GPU "$BIN" gpu --verify || VERIFIED=0
  for t in gpu_q1_0_mat_vec_bit_exact gpu_q2_0_mat_vec_bit_exact gpu_objects_are_released_on_drop; do
    stage "$t" ignored "$t"
  done
fi

fetch() {  # the model from its pin's revision, then bankML's own verify (guard → sha256 pin)
  local stem="$1" fork="$FORKS/$1.gguf.FORK.json" file=".models/$1.gguf" url
  [ -f "$fork" ] || { echo "no pin $fork"; return 1; }
  if [ ! -f "$file" ]; then
    url="$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["source_url"].replace("/blob/", "/resolve/"))' "$fork")"
    echo "fetching $url"
    mkdir -p .models && curl -fL --retry 3 -sS -o "$file.part" "$url" && mv "$file.part" "$file" || return 1
  fi
  "$BIN" verify "$file" --fork "$fork"
}
HAVE=()
for m in $MODELS; do stage "model $m" fetch "$m" && HAVE+=("$m"); done

# the oracles: llama.cpp b11192's records, with the card off, allowed, and made to compute
oracles_for() {
  case "$1" in
    Bonsai-8B-Q1_0) echo "oracle_forward_model oracle_greedy_llama_server oracle_greedy_llama_server_long oracle_greedy_llama_server_deep";;
    Bonsai-1.7B-Q1_0) echo "oracle_forward_model_bonsai_1_7b oracle_llama_server_bonsai_1_7b";;
  esac
}
mode_env() {
  case "$1" in
    cpu) echo "BANKML_GPU=off";;
    gpu) echo "BANKML_GPU_UNSET=1";;
    made) echo "BANKML_GPU_FORCE=on BANKML_GPU_LIMIT=1";;
  esac
}
MODES_RUN="cpu"; [ "$VERIFIED" = 1 ] && MODES_RUN="cpu gpu made"
[ -d .models/oracle-forward ] || echo "## oracles"$'\n'"no .models/oracle-forward: the records were not copied here; the oracle stages are skipped"
if [ -d .models/oracle-forward ]; then
  for m in ${HAVE[@]+"${HAVE[@]}"}; do
    for t in $(oracles_for "$m"); do
      for mode in $MODES_RUN; do
        # shellcheck disable=SC2046
        stage "$t [$mode]" env -u BANKML_GPU -u BANKML_GPU_FORCE -u BANKML_GPU_LIMIT -u BANKML_GPU_SHARE $(mode_env "$mode") bash -c "$(declare -f ignored); ignored $t"
      done
    done
  done
fi

if [ "$SPEED" = 1 ] && [ "$VERIFIED" = 1 ]; then
  for m in ${HAVE[@]+"${HAVE[@]}"}; do
    stage "speed $m" env BANKML_FORKS="$FORKS" python3 -B testing/power_study.py "$m" --rounds "$ROUNDS" --threads "$THREADS" --idle 2 --json "${OUT%.txt}-$m.json"
    for s in $SHARES; do
      stage "speed $m, the card made to take $s of each matrix" env BANKML_FORKS="$FORKS" python3 -B testing/power_study.py "$m" --rounds 1 --threads "$THREADS" --idle 2 --share "$s"
    done
  done
elif [ "$SPEED" = 1 ]; then
  echo "## speed"; echo "the card did not verify: no speed is measured on it (the same bits first, then the speed)"
fi

echo
if [ ${#FAILED[@]} = 0 ]; then echo "# RESULT: every stage passed on ${CARD:-no card}"; else echo "# RESULT: failed — ${FAILED[*]}"; fi
echo "# record: $OUT"
[ ${#FAILED[@]} = 0 ]
