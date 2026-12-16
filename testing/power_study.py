#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""One processor, one model: what a token costs in electricity, with the CPU alone, with the GPU allowed, and with it made to help.

Each round runs the same greedy request in every mode (the order rotates) on a fresh `bankml serve --native`, with
the prompt cache off. The idle draw is measured before each run, with the model loaded. Three meters, each reported only
if this machine lets it be read; nothing is estimated:
  package   the processor chip, its integrated GPU included (RAPL; `./install.sh power` opens the counter)
  cores     the CPU cores' part of it (Intel only: AMD's counter covers the first core alone, so it is not reported)
  battery   the whole computer, measured only while it runs on battery (unplug it for this one)
The card: `gpu` lets bankML time each matrix shape and keep the card only where it is faster; `gpu made` gives it its share
of every product, without the limiter. The share is counted in the engine; `busy` is the driver's own figure for the whole
card, the desktop's drawing included (amdgpu only).
The answers must be identical in every mode, or the round is refused: the energy would not be for the same work.
    python3 testing/power_study.py [Bonsai-8B-Q1_0] [--rounds 3] [--threads 1] [--tokens 64] [--idle 20] [--json FILE]
`--threads N` also pins the server to N hardware threads. The GPU computes while generating; prompts are read by the CPU."""
import argparse, json, os, platform, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:18331"
PROMPT = ("A small computer answers questions with its own processor. It reads the question, then writes one word at a time. "
          "Explain in a short paragraph where its electricity goes, and what would make each word cost less.")
MODES = {"cpu": {"BANKML_GPU": "off"}, "gpu": {}, "gpu made": {"BANKML_GPU_FORCE": "on", "BANKML_GPU_LIMIT": "1"}}


def gpu_busy():
    for p in Path("/sys/class/drm").glob("card*/device/gpu_busy_percent"):
        try:
            return float(p.read_text())
        except (OSError, ValueError):
            pass
    return None


def get(path, body=None, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def battery_watts():
    total = None
    for d in Path("/sys/class/power_supply").glob("*"):
        try:
            if (d / "type").read_text().strip() != "Battery" or (d / "status").read_text().strip() != "Discharging":
                continue
            try:
                w = int((d / "power_now").read_text()) / 1e6
            except OSError:
                w = int((d / "current_now").read_text()) * int((d / "voltage_now").read_text()) / 1e12
            if w > 0:
                total = (total or 0) + w
        except (OSError, ValueError):
            continue
    return total


def temperature():
    for h in Path("/sys/class/hwmon").glob("*"):
        try:
            if (h / "name").read_text().strip() in ("k10temp", "coretemp", "zenpower"):
                return int((h / "temp1_input").read_text()) / 1000
        except (OSError, ValueError):
            pass
    return None


class Battery(threading.Thread):
    """The mean of a meter over a run, the battery's draw unless another is named; a reading missing at any moment (mains
    plugged in) leaves the run unmeasured."""
    def __init__(self, read=battery_watts):
        super().__init__(daemon=True)
        self.read = read
        self.seen, self.halt = [], threading.Event()

    def run(self):
        while not self.halt.is_set():
            self.seen.append(self.read())
            self.halt.wait(1)

    def stop(self):
        self.halt.set()
        self.join()
        return None if not self.seen or None in self.seen else statistics.fmean(self.seen)


def idle(seconds):
    b = Battery()
    b.start()
    seen, end = [], time.time() + seconds
    while time.time() < end:
        u = get("/bankml/usage")
        seen.append((u.get("package_watts"), u.get("core_watts")))
        time.sleep(0.5)
    mean = lambda i: None if not seen or any(s[i] is None for s in seen) else statistics.fmean(s[i] for s in seen)
    return {"package_w": mean(0), "cores_w": mean(1), "battery_w": b.stop()}


def run(a, mode):
    fork = Path(os.environ.get("BANKML_FORKS", Path.home() / ".local/share/bankml/forks")) / f"{a.model}.gguf.FORK.json"
    env = {k: v for k, v in os.environ.items() if not k.startswith("BANKML_GPU")}
    env |= {"BANKML_THREADS": str(a.threads)} | MODES[mode]
    cmd = [str(a.bin), "serve", str(root / ".models" / f"{a.model}.gguf"), "--fork", str(fork), "--native", "--listen", "127.0.0.1:18331",
           "--upstream", "127.0.0.1:18332", "--ctx", "2048"]
    cpus = sorted(os.sched_getaffinity(0))[-a.threads:]
    p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, preexec_fn=lambda: os.sched_setaffinity(0, cpus))
    ask = lambda n: get("/v1/chat/completions", {"messages": [{"role": "user", "content": PROMPT}], "max_tokens": n, "temperature": 0, "cache_prompt": False})
    try:
        for _ in range(600):
            if p.poll() is not None:
                sys.exit(f"bankml serve stopped with {p.returncode}")
            try:
                get("/bankml/usage", timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        ask(2)  # pages in, card calibrated
        rest, warm = idle(a.idle), temperature()
        b, g = Battery(), Battery(gpu_busy)
        b.start()
        g.start()
        d = ask(a.tokens)
        draw, busy = b.stop(), g.stop()
        r = get("/bankml/metrics")["records"][-1]
        g = [x for x in get("/bankml/usage").get("gpus", [])]
    finally:
        p.terminate()
        p.wait(timeout=60)
    secs = (r["prompt_ms"] + r["eval_ms"]) / 1e3
    out = {"mode": mode, "text": d["choices"][0]["message"]["content"], "prompt_tokens": r["prompt_tokens"] - r["cached_tokens"],
           "completion_tokens": r["completion_tokens"], "seconds": secs, "prompt_tps": r["prompt_tps"], "eval_tps": r["eval_tps"],
           "idle": rest, "temp_start_c": warm, "temp_end_c": temperature(), "gpus": [x["card"] for x in g]}
    for k in ("energy_j", "prompt_j", "eval_j", "core_j", "joules_per_prompt_token", "joules_per_eval_token", "gpu_share", "gpu_ms", "kernel"):
        out[k] = r.get(k)
    out["package_w"] = None if r.get("energy_j") is None else r["energy_j"] / secs
    out["cores_w"] = None if r.get("core_j") is None else r["core_j"] / secs
    out["battery_w"] = draw
    out["gpu_busy_percent"] = busy
    out["gpu_percent"] = None if r.get("gpu_share") is None else 100 * r["gpu_share"]
    # above idle: what the answer added to a computer that was on anyway
    net = lambda j, s, w, n: None if j is None or w is None or not n else (j - w * s) / n
    out["net_joules_per_prompt_token"] = net(r.get("prompt_j"), r["prompt_ms"] / 1e3, rest["package_w"], out["prompt_tokens"])
    out["net_joules_per_eval_token"] = net(r.get("eval_j"), r["eval_ms"] / 1e3, rest["package_w"], r["completion_tokens"])
    out["battery_j_per_answer_token"] = None if draw is None else draw * secs / r["completion_tokens"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="Bonsai-8B-Q1_0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--idle", type=float, default=20)
    ap.add_argument("--bin", type=Path, default=root / "target/release/bankml")
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    print(f"# {a.model} on {cpu}: {a.threads} thread(s), {a.rounds} rounds, {a.tokens} tokens greedy; load {open('/proc/loadavg').read().split()[:3]}", flush=True)
    f = lambda v, d=2: "not measured" if v is None else f"{v:.{d}f}"
    rows = []
    for n in range(a.rounds):
        pair = [run(a, m) for m in (list(MODES) * 2)[n % len(MODES):][:len(MODES)]]
        if len({(x["text"], x["completion_tokens"]) for x in pair}) != 1:
            sys.exit(f"round {n + 1}: the answers differ, the energies are not comparable")
        rows += pair
        for x in pair:
            print(f"round {n + 1} {x['mode']:>8}: read {x['prompt_tokens']} at {x['prompt_tps']:.2f} tok/s, wrote {x['completion_tokens']} at {x['eval_tps']:.2f} tok/s; "
                  f"package {f(x['package_w'])} W (idle {f(x['idle']['package_w'])}), cores {f(x['cores_w'])} W, battery {f(x['battery_w'])} W; card {f(x['gpu_percent'], 1)} % of the work, {f(x['gpu_busy_percent'], 0)} % busy; kernel {x['kernel']}; "
                  f"{f(x['temp_start_c'], 0)}→{f(x['temp_end_c'], 0)} °C", flush=True)
    med = lambda m, k: (lambda v: None if not v or None in v else statistics.median(v))([x[k] for x in rows if x["mode"] == m])
    print("\n| median | " + " | ".join(MODES) + " |\n|---|" + "---:|" * len(MODES))
    for label, k, d in [("prompt, tokens/s", "prompt_tps", 2), ("answer, tokens/s", "eval_tps", 2), ("package, W", "package_w", 2), ("CPU cores, W", "cores_w", 2),
                        ("GPU, % of the generation's work", "gpu_percent", 1), ("GPU busy, % (the desktop included)", "gpu_busy_percent", 0),
                        ("J per prompt token", "joules_per_prompt_token", 2), ("J per answer token", "joules_per_eval_token", 2),
                        ("J per prompt token, above idle", "net_joules_per_prompt_token", 2), ("J per answer token, above idle", "net_joules_per_eval_token", 2),
                        ("whole computer, W (battery)", "battery_w", 2), ("whole computer, J per answer token, prompt included", "battery_j_per_answer_token", 2)]:
        print(f"| {label} | " + " | ".join(f(med(m, k), d) for m in MODES) + " |")
    if a.json:
        a.json.write_text(json.dumps({"model": a.model, "cpu": cpu, "threads": a.threads, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
