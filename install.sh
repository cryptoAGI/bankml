#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# install.sh — bankml and Savante, from a fresh machine to a verified answer, in the order of docs/usage.md.
#
#   ./install.sh                 check, build, engine, python, canon, model, then start Savante
#   ./install.sh <step> …        run chosen steps: check build engine python canon model voice start stop restart status
#   ./install.sh restart         after a build or a pull: bankml serve again on the model it serves now (hashed and
#                                verified again), then the UIs that were running
#   curl -fsSL https://raw.githubusercontent.com/cryptoAGI/bankml/main/install.sh | bash
#                                outside a checkout: clone bankml to $BANKML_DIR (default ~/bankml) and run from there
#
#   --skip-tests   build without `cargo test --release`
#   --no-start     install everything, start nothing
#   --view         also start view mode for the LAN (0.0.0.0:7874)
#   --voice        also install Savante's Piper voice (step `voice`)
#   --space        let bankML's Hugging Face pages (huggingface.co/spaces/PYTHAI/bankml, PYTHAI/ultimate-bankml-ui
#                  and PYTHAI/bankML-UIF) talk to your bankml serve from your browser ("Your own bankML": your
#                  CPU, your verified model, a receipt): serve starts with --allow-origin for those three pages only;
#                  remembered; `./install.sh start --space` applies it now
#   --no-space     forget it (serve answers this computer only, no web page)
#   power [--remove]  opt-in, sudo: let your user read the CPU package energy counter (RAPL), so bankML can measure
#                  watts and joules per token; it asks first (PLATYPUS, CVE-2020-8694), and --remove undoes it
#   -h, --help     this text
#
# Nothing here needs sudo except the opt-in `power` step. Every download is checked before it is used: llama.cpp b11192 against its published
# sha256, and the model by the importer (the publisher's sha256, bankml guard, a FORK.json pin), as bankml serve
# refuses anything else. Environment: BANKML_DIR, BANKML_DATA (~/.local/share/bankml), BANKML_LLAMA_SERVER,
# SAVANTE_CANON (~/cryptoAGI/savante, beside jaimla and luvai; an older ~/savante is still used if it is the only one), BANKML_PYTHON, and every BANKML_* variable docs/usage.md §13 lists.
set -euo pipefail

REPO_URL="https://github.com/cryptoAGI/bankml"
LLAMA_TAG="b11192"
LLAMA_TGZ="llama-${LLAMA_TAG}-bin-ubuntu-x64.tar.gz"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/${LLAMA_TGZ}"
LLAMA_SHA256="34cf6fa5de9da0db3932c78fe15fed2fbca17451e665dac0a4f6a3c8fc881ec7"
CANON_URL="https://github.com/cryptoAGI/savante"
PIPER_URL="https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz"
PIPER_VOICE="https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_GB/cori/high"
RUST_MIN="1.99"   # rust-toolchain.toml pins 1.99.0 (the C API defines a C-variadic function); rustup fetches it
PY_MIN="3.10"
GRADIO_SPEC="gradio>=3.37,<4"   # the UI is written for Gradio 3 (its layout and scripts are Gradio 3 workarounds)
# Gradio 3 leaves its web libraries open-ended, and today's no longer serve it: starlette 1 dropped the template call it
# makes (every page answers 500), and uvicorn needs a newer websockets than Ubuntu 24.04's 10.4. These serve it.
GRADIO_WITH=("fastapi>=0.110,<0.116" "starlette<0.47" "websockets>=11,<12")

# ── where we are: a checkout, or a pipe that has to fetch one ────────────────────────────────────────────────
HERE=""
if [ -n "${BASH_SOURCE[0]:-}" ] && [ -f "${BASH_SOURCE[0]}" ]; then
  HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi
if [ -z "$HERE" ] || [ ! -f "$HERE/Cargo.toml" ] || ! grep -q '^name = "bankml"' "$HERE/Cargo.toml"; then
  dir="${BANKML_DIR:-$HOME/bankml}"
  command -v git >/dev/null || { echo "install.sh: git is required to fetch bankml" >&2; exit 1; }
  if [ -d "$dir/.git" ]; then echo ">> using the checkout at $dir"; else echo ">> cloning $REPO_URL into $dir"; git clone -q "$REPO_URL" "$dir"; fi
  exec bash "$dir/install.sh" "$@"
fi
cd "$HERE"

# ── bashmoji: glyphs and colour that degrade by themselves; a plain fallback if the file is missing ──────────
if [ -f "$HERE/tools/bashmoji.sh" ]; then
  # shellcheck source=tools/bashmoji.sh
  . "$HERE/tools/bashmoji.sh"
else
  bm_say()  { printf '>> %s\n' "$*"; }
  bm_sub()  { printf '   %s\n' "$*"; }
  bm_ok()   { printf '[ok] %s\n' "$*"; }
  bm_warn() { printf '[!] %s\n' "$*"; }
  bm_info() { printf '[i] %s\n' "$*"; }
  bm_err()  { printf '[x] %s\n' "$*" >&2; }
  bm_die()  { bm_err "$1"; exit "${2:-1}"; }
  bm_step() { printf '>> [%s/%s] %s\n' "$1" "$2" "$3"; }
  bm_link() { printf '%s' "${2:-$1}"; }
  bm_banner() { printf '%s\n' "$1"; [ -n "${2:-}" ] && printf '  %s\n' "$2"; return 0; }
fi

DATA="${BANKML_DATA:-$HOME/.local/share/bankml}"
ENV_FILE="$DATA/install.env"       # what this installer chose (engine, python), read back by later runs
BIN="$HERE/target/release/bankml"
if [ -n "${SAVANTE_CANON:-}" ]; then CANON="$SAVANTE_CANON"
elif [ ! -d "$HOME/cryptoAGI/savante" ] && [ -d "$HOME/savante" ]; then CANON="$HOME/savante"   # the pre-0.2.12 layout
else CANON="$HOME/cryptoAGI/savante"; fi
LOGS="$DATA/logs"

# ── the install log and the live line ────────────────────────────────────────────────────────────────────────
# Every run writes $LOGS/install-<UTC time>.log (install-latest.log points at it): each step, each command with its
# whole output, how long it took and how it ended. On a terminal a long command shows one live line (a spinner, the
# time so far and its latest output); piped, a heartbeat line every 30 s. A failure prints the log's last lines.
mkdir -p "$LOGS"
LOG_FILE="$LOGS/install-$(date -u +%Y%m%dT%H%M%SZ).log"
ln -sfn "$(basename "$LOG_FILE")" "$LOGS/install-latest.log"
LIVE=0; [ -t 1 ] && LIVE=1
T_START=$SECONDS CUR_STEP="" STEP_TIMES=() ACHIEVED=()
note() { printf '%s %s\n' "$(date -u +%H:%M:%SZ)" "$*" >> "$LOG_FILE"; }
# every ✔ is an achievement: shown as it happens, written to the log, and listed again at the end
eval "$(declare -f bm_ok | sed '1s/^bm_ok/bm__ok_print/')"
bm_ok() { bm__ok_print "DONE      $*"; ACHIEVED+=("$*"); note "DONE $*"; }
verified() { bm__ok_print "VERIFIED  $*"; ACHIEVED+=("VERIFIED $*"); note "VERIFIED $*"; }
eval "$(declare -f bm_err | sed '1s/^bm_err/bm__err_print/')"
bm_err() { bm__err_print "$@"; note "ERROR $*"; }
took() { local s=$(( SECONDS - $1 )); if [ $s -ge 60 ]; then printf '%dm %02ds' $((s / 60)) $((s % 60)); else printf '%ds' $s; fi; }
latest() { tail -c +"$(( ${2:-0} + 1 ))" "$LOG_FILE" | tail -c 4096 | tr '\r' '\n' | grep -v -e '^[[:space:]]*$' -e '^[0-9:]*Z ' | tail -n 1 | cut -c1-"$1" || true; }
state_of() {  # GETTING while the newest output is a download or a clone, else DOING
  case "$1" in hashing*) echo DOING;; [Dd]ownloading*|Collecting*|Receiving*|Cloning*|remote:*) echo GETTING;; *) echo DOING;; esac
}
run_logged() {  # run_logged LABEL CMD…: CMD's output to the log, a live line meanwhile, then ok with its time or the error
  local label="$1"; shift
  local t0=$SECONDS rc=0 pid k=0 spin='|/-\' w l off
  note "▶ $label: $*"
  off=$(stat -c %s "$LOG_FILE" 2>/dev/null || wc -c < "$LOG_FILE")   # the live line shows this command's output only
  "$@" >> "$LOG_FILE" 2>&1 < /dev/null &
  pid=$!
  if [ "$LIVE" = 1 ]; then
    printf '\033[?25l'   # the cursor hidden while the line moves; shown again below and on exit
    while kill -0 "$pid" 2>/dev/null; do
      w=$(( $(tput cols 2>/dev/null || echo 100) - ${#label} - 16 )); [ $w -lt 10 ] && w=10
      l="$(latest $w "$off")"
      printf '\r\033[K%s %-8s %s %s · %s' "${spin:$((k % 4)):1}" "$(state_of "$l")" "$label" "$(took $t0)" "$l"
      k=$((k + 1)); sleep 1
    done
    printf '\r\033[K\033[?25h'
  else
    while kill -0 "$pid" 2>/dev/null; do
      sleep 1; k=$((k + 1))
      [ $((k % 30)) = 0 ] && { l="$(latest 100 "$off")"; printf '  %-8s %s, %s so far: %s\n' "$(state_of "$l")" "$label" "$(took $t0)" "$l"; }
    done
  fi
  wait "$pid" || rc=$?
  if [ "$rc" = 0 ]; then
    note "ok: $label in $(took $t0)"; bm__ok_print "DONE      $label in $(took $t0)"
  else
    note "FAILED: $label, exit $rc after $(took $t0)"
    bm_err "$label failed (exit $rc) after $(took $t0). The last lines of the log:"
    tail -n 25 "$LOG_FILE" | sed 's/^/   │ /' >&2
    return "$rc"
  fi
}
finish() {  # on exit: the result, the time each step took, and where the log is
  local rc=$? s
  [ "$LIVE" = 1 ] && printf '\033[?25h'
  [ ${#STEP_TIMES[@]} -gt 0 ] || [ -n "$CUR_STEP" ] || return 0
  echo
  if [ "$rc" = 0 ]; then
    note "RESULT ok in $(took $T_START)"
    if printf '%s\n' "${STEPS[@]}" | grep -qxE 'build|model'; then bm_say "bankML installed in $(took $T_START)"; else bm_say "done in $(took $T_START)"; fi
  else
    note "RESULT failed at $CUR_STEP (exit $rc) after $(took $T_START)"
    bm_err "bankML install stopped at: $CUR_STEP (exit $rc), after $(took $T_START)"
    bm_sub "fix what the lines above name, then run the same command again: finished steps are quick the second time"
  fi
  [ -n "$CUR_STEP" ] && STEP_TIMES+=("FAILED|$CUR_STEP|$(took $t_step)|$(step_done "$ach_from")")
  local mark name t what v=0
  for s in "${ACHIEVED[@]}"; do [[ "$s" == VERIFIED* ]] && v=$((v + 1)); done
  bm_sub "${#ACHIEVED[@]} done, $v of them verified:"
  for s in "${STEP_TIMES[@]}"; do
    IFS='|' read -r mark name t what <<< "$s"
    printf '  %-8s %-44s %7s  %s\n' "$mark" "$name" "$t" "$what"
  done
  bm_sub "log: $LOG_FILE"
}
step_done() { local IFS=$'\x1f' j; j="${ACHIEVED[*]:$1}"; printf '%s' "${j//$'\x1f'/ · }"; }
t_step=$SECONDS ach_from=0
trap finish EXIT
trap 'exit 130' INT TERM

# ── options ──────────────────────────────────────────────────────────────────────────────────────────────────
SKIP_TESTS=0 NO_START=0 WITH_VIEW=0 WITH_VOICE=0 POWER_REMOVE=0 SPACE_CHOICE=""
# the web pages --space lets reach bankml serve: bankML's Hugging Face pages (the classic Space, the ultimate input
# field, and bankML UIF, its experimental cypherpunk4096 edition)
SPACE_ORIGIN="https://pythai-bankml.static.hf.space,https://pythai-ultimate-bankml-ui.static.hf.space,https://pythai-bankml-uif.static.hf.space"
STEPS=()
for a in "$@"; do
  case "$a" in
    --skip-tests) SKIP_TESTS=1;;
    --no-start)   NO_START=1;;
    --view)       WITH_VIEW=1;;
    --voice)      WITH_VOICE=1;;
    --remove)     POWER_REMOVE=1;;
    --space)      SPACE_CHOICE=on;;
    --no-space)   SPACE_CHOICE=off;;
    -h|--help)    sed -n '3,/^#   -h, --help/p' "$HERE/install.sh" | sed 's/^# \{0,1\}//'; exit 0;;
    check|build|engine|python|canon|model|voice|start|stop|restart|status|power) STEPS+=("$a");;
    *) bm_die "unknown argument: $a (see ./install.sh --help)" 2;;
  esac
done
if [ ${#STEPS[@]} -eq 0 ]; then
  STEPS=(check build engine python canon model)
  [ "$WITH_VOICE" = 1 ] && STEPS+=(voice)
  [ "$NO_START" = 1 ] || STEPS+=(start)
fi

# ── small helpers ────────────────────────────────────────────────────────────────────────────────────────────
have() { command -v "$1" >/dev/null 2>&1; }
# version_ge A B: A >= B for dotted versions
version_ge() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
save_env() {  # save_env KEY VALUE: remember a choice in $ENV_FILE
  mkdir -p "$DATA"; touch "$ENV_FILE"
  grep -v "^$1=" "$ENV_FILE" > "$ENV_FILE.tmp" || true
  printf '%s=%q\n' "$1" "$2" >> "$ENV_FILE.tmp"; mv "$ENV_FILE.tmp" "$ENV_FILE"
}
# shellcheck disable=SC1090
[ -f "$ENV_FILE" ] && . "$ENV_FILE"
# --space / --no-space: remembered for sAGI/models.py, which starts serve; given with `start`, the running services
# stop first, so the carrier comes back with (or without) --allow-origin
if [ -n "$SPACE_CHOICE" ]; then
  if [ "$SPACE_CHOICE" = on ]; then INSTALL_ALLOW_ORIGIN="$SPACE_ORIGIN"; else INSTALL_ALLOW_ORIGIN=""; fi
  save_env INSTALL_ALLOW_ORIGIN "$INSTALL_ALLOW_ORIGIN"
  if printf '%s\n' "${STEPS[@]}" | grep -qx start && ! printf '%s\n' "${STEPS[@]}" | grep -qx stop; then STEPS=(stop "${STEPS[@]}"); fi
fi
sha256_of() { if have sha256sum; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi; }
fetch() {  # fetch URL FILE: resumable download
  local bar=--silent; [ -t 2 ] && bar=--progress-bar
  curl -fL "$bar" --retry 3 --retry-delay 2 -C - -o "$2" "$1" || curl -fL "$bar" --retry 3 -o "$2" "$1"
}
listening() { ss -ltn 2>/dev/null | awk '{print $4}' | grep -q ":$1\$"; }
# pid_on PORT: the pid of this user's process listening on PORT (never by pattern-matching command lines)
pid_on() { ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2 || true; }  # nothing listening: empty, never an error under set -e

# the engine: an explicit BANKML_LLAMA_SERVER, else what a previous run installed, else the importer's default
LLAMA_SERVER="${BANKML_LLAMA_SERVER:-${INSTALL_LLAMA_SERVER:-}}"
if [ -z "$LLAMA_SERVER" ]; then
  for c in "$DATA/llama-$LLAMA_TAG/llama-server" "$HOME/sAGI/bonsai/llama-$LLAMA_TAG/llama-server"; do
    [ -x "$c" ] && { LLAMA_SERVER="$c"; break; }
  done
fi
PY="${BANKML_PYTHON:-${INSTALL_PYTHON:-python3}}"

# ── the steps ────────────────────────────────────────────────────────────────────────────────────────────────
step_check() {
  local bad=0 v
  if have cargo; then
    v="$(cargo --version | awk '{print $2}')"
    if version_ge "$v" "$RUST_MIN"; then bm_ok "Rust $v"; else bm_err "Rust $v is older than $RUST_MIN: install rustup (it reads rust-toolchain.toml and fetches 1.99.0), or rustup toolchain install 1.99.0"; bad=1; fi
  else
    bm_err "Rust is missing: curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh, then open a new shell"; bad=1
  fi
  if have python3; then
    v="$(python3 -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
    if version_ge "$v" "$PY_MIN"; then bm_ok "Python $v"; else bm_err "Python $v is older than $PY_MIN"; bad=1; fi
  else
    bm_err "python3 is missing"; bad=1
  fi
  for t in git curl tar ss; do
    if have "$t"; then bm_ok "$t"; else bm_err "$t is missing"; bad=1; fi
  done
  if have sha256sum || have shasum; then bm_ok "sha256sum"; else bm_err "sha256sum (coreutils) is missing"; bad=1; fi
  case "$(uname -s)/$(uname -m)" in
    Linux/x86_64) bm_ok "Linux x86_64";;
    *) bm_warn "$(uname -s)/$(uname -m): the engine download is Linux x86_64 only; set BANKML_LLAMA_SERVER to your own llama.cpp $LLAMA_TAG llama-server";;
  esac
  if grep -qw avx2 /proc/cpuinfo 2>/dev/null; then bm_ok "AVX2: bankml's fast kernels"; else bm_warn "no AVX2: bankml falls back to its scalar kernels (correct, slower)"; fi
  if [ -r /proc/meminfo ]; then
    local total avail
    total=$(awk '/MemTotal/ {printf "%.1f", $2/1048576}' /proc/meminfo)
    avail=$(awk '/MemAvailable/ {printf "%.1f", $2/1048576}' /proc/meminfo)
    bm_info "RAM ${total} GB, ${avail} GB available (the 1-bit 8B model maps 1.16 GB; the stack runs in about 2 GB)"
  fi
  local free_gb
  free_gb=$(df -Pk "$HERE" | awk 'NR==2 {printf "%.1f", $4/1048576}')
  bm_info "disk ${free_gb} GB free here (the default model is 1.16 GB; the importer keeps 1.5 GB spare)"
  [ "$bad" = 0 ] || bm_die "fix the items marked above, then run ./install.sh again"
}

step_build() {
  bm_sub "cargo build --release (no crates: bankml has no dependencies; the first build takes a few minutes)"
  run_logged "compiling bankml" cargo build --release
  if [ "$SKIP_TESTS" = 1 ]; then
    bm_info "tests skipped (--skip-tests)"
  else
    bm_sub "cargo test --release (unit + end-to-end, offline): each test's name passes by on the line below"
    local from; from=$(wc -l < "$LOG_FILE")
    run_logged "testing bankml" cargo test --release
    local r; r="$(tail -n +"$from" "$LOG_FILE" | awk '/^test result:/ { p += $4; f += $6; i += $8 } END { printf "%d tests passed, %d failed, %d ignored", p, f, i }')"
    verified "$r"
  fi
  bm_ok "$("$BIN" version)"
}

step_engine() {
  if [ -n "$LLAMA_SERVER" ] && [ -x "$LLAMA_SERVER" ]; then
    bm_ok "llama-server: $LLAMA_SERVER"
    save_env INSTALL_LLAMA_SERVER "$LLAMA_SERVER"
    return
  fi
  [ "$(uname -s)/$(uname -m)" = "Linux/x86_64" ] ||
    bm_die "no llama.cpp $LLAMA_TAG build for $(uname -s)/$(uname -m) here: build it, then set BANKML_LLAMA_SERVER"
  local tgz="$DATA/$LLAMA_TGZ" got
  mkdir -p "$DATA"
  if [ -f "$tgz" ] && [ "$(sha256_of "$tgz")" = "$LLAMA_SHA256" ]; then
    verified "$LLAMA_TGZ already here, sha256 matches the published one"
  else
    rm -f "$tgz"   # absent, or not the published file: start clean
    bm_sub "downloading llama.cpp $LLAMA_TAG (17 MB)"
    fetch "$LLAMA_URL" "$tgz"
    got="$(sha256_of "$tgz")"
    if [ "$got" != "$LLAMA_SHA256" ]; then
      rm -f "$tgz"
      bm_die "$LLAMA_TGZ sha256 $got is not the published $LLAMA_SHA256: refused"
    fi
    verified "$LLAMA_TGZ sha256 matches the published one (${LLAMA_SHA256:0:16}…)"
  fi
  tar -xzf "$tgz" -C "$DATA"
  LLAMA_SERVER="$DATA/llama-$LLAMA_TAG/llama-server"
  [ -x "$LLAMA_SERVER" ] || bm_die "the archive did not contain llama-$LLAMA_TAG/llama-server"
  save_env INSTALL_LLAMA_SERVER "$LLAMA_SERVER"
  bm_ok "llama-server: $LLAMA_SERVER"
}

# importing gradio proves little: launch() serves a page on a free port of this computer, fetches it and fails unless it
# answers, so a Python whose web libraries do not fit Gradio 3 is found here and not when the UI starts
gradio_serves() {
  note "does $1 serve a Gradio page?"
  GRADIO_ANALYTICS_ENABLED=False "$1" - >> "$LOG_FILE" 2>&1 <<'PY'
import socket
import gradio, numpy
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
with gradio.Blocks() as page:
    gradio.Markdown("bankML")
page.launch(server_name="127.0.0.1", server_port=port, prevent_thread_lock=True, quiet=True, show_api=False)
page.close()
PY
}
gradio_versions() { "$PY" -c 'import gradio, numpy; print("gradio", gradio.__version__, "· numpy", numpy.__version__)'; }

step_python() {
  if gradio_serves "$PY"; then
    verified "$(gradio_versions) serves a page ($PY)"
    save_env INSTALL_PYTHON "$PY"
    return
  fi
  local venv="$DATA/venv"
  bm_sub "$PY has no gradio and numpy that serve a page: installing $GRADIO_SPEC and numpy into $venv"
  python3 -m venv --system-site-packages "$venv" ||
    bm_die "python3 -m venv failed (on Debian/Ubuntu: sudo apt install python3-venv), or set BANKML_PYTHON"
  run_logged "upgrading pip" "$venv/bin/python" -m pip install --progress-bar off --upgrade pip
  run_logged "installing $GRADIO_SPEC and numpy" "$venv/bin/python" -m pip install --progress-bar off "$GRADIO_SPEC" "${GRADIO_WITH[@]}" numpy
  PY="$venv/bin/python"
  bm_sub "serving one page to check it (the first load builds matplotlib's font cache: up to a minute)"
  gradio_serves "$PY" || bm_die "gradio is installed in $venv but does not serve a page: see $LOG_FILE"
  save_env INSTALL_PYTHON "$PY"
  verified "$(gradio_versions) serves a page ($PY)"
}

step_canon() {
  if [ -d "$CANON" ]; then
    bm_ok "Savante's canon: $CANON (left as it is: the canon is read-only)"
  else
    bm_sub "cloning $CANON_URL into $CANON"
    mkdir -p "$(dirname "$CANON")"
    run_logged "cloning Savante's canon" git clone "$CANON_URL" "$CANON"
    bm_ok "Savante's canon: $CANON"
  fi
}

# the importer runs with the engine and binary this installer chose
importer() { BANKML_LLAMA_SERVER="$LLAMA_SERVER" BANKML_BIN="$BIN" "$PY" -B sAGI/models.py "$@"; }

model_first_run() { BANKML_PROGRESS=1 importer first-run > "$LOGS/first-run.json"; }
step_model() {
  [ -x "$BIN" ] || bm_die "no $BIN yet: run ./install.sh build"
  [ -n "$LLAMA_SERVER" ] && [ -x "$LLAMA_SERVER" ] || bm_die "no llama-server yet: run ./install.sh engine"
  mkdir -p "$LOGS"
  bm_sub "Bonsai-8B 1-bit: imported only if absent (1.16 GB), checked against the publisher's sha256, guarded and pinned,"
  bm_sub "then bankml serve verifies it and starts llama-server on it. The first start hashes the whole file."
  run_logged "the model: download if absent, verify, start" model_first_run
  note "first-run: $(tr -d '\n' < "$LOGS/first-run.json" | cut -c1-600)"
  if curl -fsS --max-time 5 http://127.0.0.1:18093/bankml >/dev/null 2>&1; then
    local l
    verified "bankml serve answers on 127.0.0.1:18093 with a verified model"
    l="$("$PY" - "$LOGS/first-run.json" <<'PY' || true
import json, sys
v = json.load(open(sys.argv[1])).get("verified") or {}
if v.get("model_sha256"):
    print(f"model {str(v.get('model', '?')).rsplit('/', 1)[-1]}, sha256 {v['model_sha256'][:16]}…")
PY
)"; [ -n "$l" ] && verified "$l"
  else
    bm_die "bankml serve did not come up: see $DATA/savante/carrier.log and docs/usage.md §12"
  fi
}

step_voice() {
  local dir="${BANKML_PIPER:-$DATA/piper}" f
  mkdir -p "$dir"
  if [ -x "$dir/piper/piper" ]; then
    bm_ok "Piper: $dir/piper/piper"
  else
    bm_sub "downloading Piper 2023.11.14-2"
    fetch "$PIPER_URL" "$dir/piper_linux_x86_64.tar.gz"
    tar -xzf "$dir/piper_linux_x86_64.tar.gz" -C "$dir"
    bm_ok "Piper: $dir/piper/piper"
  fi
  for f in en_GB-cori-high.onnx en_GB-cori-high.onnx.json MODEL_CARD; do
    [ -s "$dir/$f" ] || fetch "$PIPER_VOICE/$f" "$dir/$f"
  done
  bm_ok "voice en_GB-cori-high (public-domain LibriVox recordings)"
  bm_info "render her clips once, one render at a time on a small machine: $PY sAGI/speak.py"
}

start_ui() {  # start_ui NAME PORT ARGS…: a detached UI with its own log
  local name="$1" port="$2"; shift 2
  if listening "$port"; then bm_ok "$name already on :$port"; return; fi
  mkdir -p "$LOGS"
  BANKML_LLAMA_SERVER="$LLAMA_SERVER" BANKML_BIN="$BIN" SAVANTE_CANON="$CANON" \
    setsid nohup "$PY" -B "$@" > "$LOGS/$name.log" 2>&1 < /dev/null &
  local i
  for i in $(seq 1 60); do listening "$port" && break; sleep 1; done
  if listening "$port"; then bm_ok "$name on :$port (log: $LOGS/$name.log)"; else bm_die "$name did not start: see $LOGS/$name.log"; fi
}

step_start() {
  start_ui interact 7873 sAGI/savante.py --mode interact --port 7873
  start_ui console 7875 sAGI/console.py --port 7875
  [ "$WITH_VIEW" = 1 ] && start_ui view 7874 sAGI/view.py --host 0.0.0.0 --port 7874
  echo
  bm_say "Savante is ready"
  bm_sub "talk:   $(bm_link http://127.0.0.1:7873)   (this computer only)"
  bm_sub "bankML: $(bm_link http://127.0.0.1:7875)   (the engine itself: Ask · Admin · Receipts · Logs)"
  [ "$WITH_VIEW" = 1 ] && bm_sub "watch:  http://<this computer's LAN address>:7874"
  bm_sub "check:  curl -s 127.0.0.1:18093/bankml"
  if [ -n "${INSTALL_ALLOW_ORIGIN:-}" ]; then
    bm_sub "web:    huggingface.co/spaces/PYTHAI/bankml → \"Your own bankML\" reaches this bankml serve (./install.sh start --no-space to stop it)"
  fi
  bm_sub "docs:   $(bm_link https://cryptoagi.github.io/bankml/)"
}

step_stop() {
  local port pid
  for port in 7875 7874 7873 18093 18092; do
    pid="$(pid_on "$port")"
    if [ -n "$pid" ]; then
      kill "$pid" 2>/dev/null && bm_ok "stopped :$port (pid $pid)"
    else
      bm_info ":$port was not running"
    fi
  done
}

# restart: a fresh bankml serve on the model it serves now (models.py restart: same file, resources and origin, hashed
# and verified again; the default model when nothing serves), then the UIs that were running, so a build or a pull is
# what answers. An answer being written is cut off: restart between answers.
step_restart() {
  [ -x "$BIN" ] || bm_die "no $BIN yet: run ./install.sh build"
  [ -n "$LLAMA_SERVER" ] && [ -x "$LLAMA_SERVER" ] || bm_die "no llama-server yet: run ./install.sh engine"
  mkdir -p "$LOGS"
  local was=() port pid old new i
  for port in 7873 7875 7874; do listening "$port" && was+=("$port"); done
  old="$(pid_on 18093)"
  bm_sub "bankml serve: stopped and started again on the same model; the whole file is hashed again ($("$BIN" version))"
  importer restart > "$LOGS/restart.json" || bm_die "the restart failed: see $LOGS/restart.json and $DATA/savante/carrier.log"
  new="$(pid_on 18093)"
  if [ -n "$new" ] && [ "$new" != "$old" ] && curl -fsS --max-time 5 http://127.0.0.1:18093/bankml >/dev/null 2>&1; then
    verified "bankml serve answers on 127.0.0.1:18093 (pid ${old:-none} → $new)"
  else
    bm_die "bankml serve did not come back as a new process: see $LOGS/restart.json and $DATA/savante/carrier.log"
  fi
  for port in "${was[@]}"; do
    pid="$(pid_on "$port")"
    [ -n "$pid" ] && kill "$pid" 2>/dev/null
    for i in $(seq 1 50); do listening "$port" || break; sleep 0.2; done
    case "$port" in
      7873) start_ui interact 7873 sAGI/savante.py --mode interact --port 7873;;
      7875) start_ui console 7875 sAGI/console.py --port 7875;;
      7874) start_ui view 7874 sAGI/view.py --host 0.0.0.0 --port 7874;;
    esac
  done
  [ ${#was[@]} -gt 0 ] || bm_info "no UI was running: ./install.sh start starts them"
}

step_status() {
  local port name
  for port in 18092:llama-server 18093:"bankml serve" 7873:interact 7874:view 7875:"bankML console"; do
    name="${port#*:}"; port="${port%%:*}"
    if listening "$port"; then bm_ok "$name on :$port"; else bm_info "$name not running (:$port)"; fi
  done
  if curl -fsS --max-time 3 http://127.0.0.1:18093/bankml > "$DATA/.status.json" 2>/dev/null; then
    "$PY" - "$DATA/.status.json" <<'PY' || true
import json, sys
s = json.load(open(sys.argv[1]))
print("   verified:", s.get("verified"), "·", s.get("model", "?").rsplit("/", 1)[-1], "· sha256", str(s.get("model_sha256", "?"))[:16] + "…")
PY
  fi
  [ -x "$BIN" ] && bm_info "$("$BIN" version)"
  bm_info "web page allowed (--space): ${INSTALL_ALLOW_ORIGIN:-none — this computer only}"
  bm_info "engine: ${LLAMA_SERVER:-not installed} · python: $PY"
}

# ── run ──────────────────────────────────────────────────────────────────────────────────────────────────────
# power: the CPU package energy counter (RAPL) is root-only since 2020 because fine-grained energy readings are a
# side channel (PLATYPUS, CVE-2020-8694). This opens it to one group, `rapl`, that your user joins — never to every
# user — so bankML (never root) can report watts and joules per token. Opt-in, asked first, undone by --remove.
RAPL_RULE=/etc/udev/rules.d/60-bankml-rapl.rules
step_power() {
  local f
  if [ "$POWER_REMOVE" = 1 ]; then
    sudo rm -f "$RAPL_RULE"
    for f in /sys/class/powercap/intel-rapl:*/energy_uj; do [ -e "$f" ] && sudo chgrp root "$f" && sudo chmod g-r "$f"; done
    sudo udevadm control --reload
    bm_ok "removed: the energy counter is root-only again (the rapl group is left in place; delete it with: sudo groupdel rapl)"
    return
  fi
  if [ -z "$(ls /sys/class/powercap/intel-rapl:*/energy_uj 2>/dev/null)" ]; then
    bm_warn "no RAPL counter on this machine (/sys/class/powercap/intel-rapl:*): power stays 'not measured'"; return
  fi
  if [ -r /sys/class/powercap/intel-rapl:0/energy_uj ]; then bm_ok "the energy counter is already readable by $USER"; return; fi
  bm_info "This lets the group 'rapl' (and $USER in it) read the CPU package energy counter."
  bm_info "Energy readings are a known side channel (PLATYPUS, CVE-2020-8694): only do this on a machine whose users you trust."
  if [ "${BANKML_POWER_YES:-}" != 1 ]; then
    [ -t 0 ] || bm_die "not a terminal: set BANKML_POWER_YES=1 to agree non-interactively" 2
    local ans; read -r -p "  Allow it? [y/N] " ans
    case "$ans" in y|Y|yes) ;; *) bm_info "left as it is: power stays 'not measured'"; return;; esac
  fi
  getent group rapl >/dev/null || sudo groupadd --system rapl
  sudo usermod -aG rapl "$USER"
  printf '%s\n' "# bankML (./install.sh power): the rapl group may read the CPU package energy counter. Undo: ./install.sh power --remove" \
    'ACTION=="add", SUBSYSTEM=="powercap", KERNEL=="intel-rapl:*", RUN+="/bin/chgrp rapl /sys%p/energy_uj", RUN+="/bin/chmod g+r /sys%p/energy_uj"' \
    | sudo tee "$RAPL_RULE" >/dev/null
  sudo udevadm control --reload
  sudo udevadm trigger --subsystem-match=powercap --action=add
  bm_ok "rule installed: $RAPL_RULE"
  bm_info "log out and back in (or run: newgrp rapl) for the group to apply; then GET /bankml/usage shows package_watts"
}

title() {
  case "$1" in
    check)  echo "checking this machine";;
    build)  echo "building bankml";;
    engine) echo "llama.cpp $LLAMA_TAG, verified";;
    python) echo "Python for the Savante UI";;
    canon)  echo "Savante's canon";;
    model)  echo "the model, verified, and bankml serve";;
    voice)  echo "Savante's voice (Piper)";;
    start)  echo "starting Savante";;
    stop)   echo "stopping bankml and Savante";;
    restart) echo "restarting bankml serve on the same model, and the UIs";;
    status) echo "status";;
    power)  echo "power measurement (RAPL), opt-in";;
  esac
}

bm_banner "bankml installer" "verified low-bit inference for the CPU you already have · $(bm_link https://cryptoagi.github.io/bankml/ docs)"
echo
n=${#STEPS[@]} i=0
note "bankml installer: steps ${STEPS[*]} · $(uname -srm) · $(nproc 2>/dev/null || echo ?) CPUs · $(df -h "$HERE" | awk 'NR==2 {print $4 " free"}')"
bm_sub "log: $LOG_FILE"
bm_sub "GETTING while it downloads · DOING while it works · DONE when it ends · VERIFIED when it is checked"
echo
for s in "${STEPS[@]}"; do
  i=$((i + 1))
  CUR_STEP="[$i/$n] $(title "$s")"; t_step=$SECONDS; ach_from=${#ACHIEVED[@]}
  note "── step $CUR_STEP"
  bm_step "$i" "$n" "$(title "$s")"
  "step_$s"
  STEP_TIMES+=("DONE|$CUR_STEP|$(took $t_step)|$(step_done "$ach_from")")
  note "── step $CUR_STEP: ok in $(took $t_step)"
  echo
done
CUR_STEP=""
