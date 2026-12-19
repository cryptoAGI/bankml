#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""One processor, one model: what a token costs in electricity, with the CPU alone, with the GPU allowed, and with it made to help.

Each round runs the same greedy request in every mode (the order rotates) on a fresh `bankml serve --native`, with
the prompt cache off. The idle draw is measured before each run, with the model loaded. Three meters, each reported only
if this machine lets it be read; nothing is estimated:
  package   the processor chip, its integrated GPU included (RAPL; `./install.sh power` opens the counter)
  cores     the CPU cores' part of it (Intel only: AMD's counter covers the first core alone, so it is not reported)
  battery   the whole computer, measured only while it runs on battery (unplug it for this one; `--battery` refuses to
            start on mains, so a study meant to measure the whole computer is not run for nothing)
A meter that reads nothing is named with its reason, in the heading and under the table, from the engine's own
`core_sensor` and `battery_sensor`. The battery's figure also says how many readings it is the mean of and how many of
them differed: a battery that renews its figure every few seconds gives a short answer only one or two.
The card: `gpu` lets bankML time each matrix shape and keep the card only where it is faster; `gpu made` gives it its share
of every product, without the limiter. The share is counted in the engine. The driver's
`gpu_busy_percent` is not used: on a Vega 3 it read 100 at rest and 0 through every run.
The answers must be identical in every mode, or the round is refused: the energy would not be for the same work.
    python3 testing/power_study.py [Bonsai-8B-Q1_0] [--rounds 3] [--threads 1] [--tokens 64] [--idle 20] [--battery] [--json FILE]
`--threads N` also pins the server to N hardware threads. The GPU computes while generating; prompts are read by the CPU."""
import argparse, json, os, platform, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:18331"
PROMPT = ("A small computer answers questions with its own processor. It reads the question, then writes one word at a time. "
          "Explain in a short paragraph where its electricity goes, and what would make each word cost less.")
MODES = {"cpu": {"BANKML_GPU": "off"}, "gpu": {}, "gpu made": {"BANKML_GPU_FORCE": "on", "BANKML_GPU_LIMIT": "1"}}


def get(path, body=None, timeout=3600):
    req = urllib.request.Request(BASE + path, json.dumps(body).encode() if body else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


CORES = {"one-core": "this AMD processor keeps a counter per core and Linux reads the first core's alone",
         "locked": "only root may read the counter (./install.sh power)", "none": "this processor has no counter for its cores"}
BATTERY = {"mains": "plugged in, the battery measures nothing: unplug and run again for the whole computer",
           "silent": "the battery reports neither power nor current", "none": "this computer has no battery"}


def why(u):
    """The engine's reasons for the two meters that may read nothing: {"cores": text or None, "battery": text or None}."""
    c, b = u.get("core_sensor"), u.get("battery_sensor")
    old = "this engine gives no reason (0.4.93 or before)"
    return {"cores": None if c == "ok" else CORES.get(c, old), "battery": None if b == "ok" else BATTERY.get(b, old)}


def battery_watts(base=Path("/sys/class/power_supply")):
    total = None
    for d in base.glob("*"):
        try:
            if (d / "type").read_text().strip() != "Battery" or (d / "status").read_text().strip() != "Discharging":
                continue
            if (d / "scope").is_file() and (d / "scope").read_text().strip() == "Device":
                continue  # a mouse's or a headset's battery is not the computer's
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
    """The mean battery draw over a run; a reading missing at any moment (mains plugged in) leaves the run unmeasured."""
    def __init__(self):
        super().__init__(daemon=True)
        self.seen, self.halt = [], threading.Event()

    def run(self):
        while not self.halt.is_set():
            self.seen.append(battery_watts())
            self.halt.wait(1)

    def stop(self):
        self.halt.set()
        self.join()
        return None if not self.seen or None in self.seen else statistics.fmean(self.seen)

    def readings(self):
        """How many readings the mean is of, and how many of them differed from the one before."""
        if not self.seen or None in self.seen:
            return None
        return {"readings": len(self.seen), "changes": sum(1 for a, b in zip(self.seen, self.seen[1:]) if a != b)}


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
    if a.share is not None and mode == "gpu made":
        env["BANKML_GPU_SHARE"] = str(a.share)  # a discrete card may deserve far more than the calibrated share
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
        b = Battery()
        b.start()
        d = ask(a.tokens)
        draw = b.stop()
        r = get("/bankml/metrics")["records"][-1]
        use = get("/bankml/usage")
        g = [x for x in use.get("gpus", [])]
    finally:
        p.terminate()
        p.wait(timeout=60)
    secs = (r["prompt_ms"] + r["eval_ms"]) / 1e3
    out = {"mode": mode, "text": d["choices"][0]["message"]["content"], "prompt_tokens": r["prompt_tokens"] - r["cached_tokens"],
           "completion_tokens": r["completion_tokens"], "seconds": secs, "prompt_tps": r["prompt_tps"], "eval_tps": r["eval_tps"],
           "idle": rest, "temp_start_c": warm, "temp_end_c": temperature(), "gpus": [x["card"] for x in g],
           "why": why(use), "power_source": use.get("power_source"), "battery_percent": use.get("battery_percent"), "battery_readings": b.readings()}
    for k in ("energy_j", "prompt_j", "eval_j", "core_j", "joules_per_prompt_token", "joules_per_eval_token", "gpu_share", "gpu_ms", "kernel"):
        out[k] = r.get(k)
    out["package_w"] = None if r.get("energy_j") is None else r["energy_j"] / secs
    out["cores_w"] = None if r.get("core_j") is None else r["core_j"] / secs
    out["battery_w"] = draw
    out["gpu_percent"] = None if r.get("gpu_share") is None else 100 * r["gpu_share"]
    # above idle: what the answer added to a computer that was on anyway
    net = lambda j, s, w, n: None if j is None or w is None or not n else (j - w * s) / n
    out["net_joules_per_prompt_token"] = net(r.get("prompt_j"), r["prompt_ms"] / 1e3, rest["package_w"], out["prompt_tokens"])
    out["net_joules_per_eval_token"] = net(r.get("eval_j"), r["eval_ms"] / 1e3, rest["package_w"], r["completion_tokens"])
    out["battery_j_per_answer_token"] = None if draw is None else draw * secs / r["completion_tokens"]
    out["net_battery_w"] = None if draw is None or rest["battery_w"] is None else draw - rest["battery_w"]
    return out


def heading(x):
    """One line before the first round: what feeds the computer, and each meter that will read nothing, with its reason."""
    src = {"mains": "on mains", "battery": "on battery"}.get(x.get("power_source"), "power supply not reported")
    pct = "" if x.get("battery_percent") is None else f", battery at {x['battery_percent']} %"
    out = f"# power: {src}{pct}"
    for name in ("cores", "battery"):
        if x["why"][name]:
            out += f"\n# {name} not measured: {x['why'][name]}"
    return out


def footer(rows):
    """Under the table: why a row reads "not measured", once per reason; and a battery figure resting on too few changes."""
    out = []
    for name, key in (("CPU cores", "cores"), ("whole computer (battery)", "battery")):
        reasons = sorted({x["why"][key] for x in rows if x["why"][key]})
        measured = [x for x in rows if x[{"cores": "cores_w", "battery": "battery_w"}[key]] is not None]
        if reasons and len(measured) < len(rows):
            out.append(f"{name} not measured: " + "; ".join(reasons) + (f" ({len(rows) - len(measured)} of {len(rows)} runs)" if measured else "") + ".")
    few = [x for x in rows if x["battery_readings"] and x["battery_readings"]["changes"] < 3]
    if few:
        out.append(f"The battery renewed its figure fewer than 3 times in {len(few)} of {len(rows)} runs: use more --tokens for a longer answer before trusting the whole-computer rows.")
    return ([""] + out) if out else []


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="Bonsai-8B-Q1_0")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--idle", type=float, default=20)
    ap.add_argument("--share", type=float, help="the share of each 1-bit matrix the card takes in `gpu made` (BANKML_GPU_SHARE)")
    ap.add_argument("--bin", type=Path, default=root / "target/release/bankml")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--battery", action="store_true", help="refuse to start unless the computer runs on its battery (the whole-computer meter)")
    a = ap.parse_args()
    if a.battery and battery_watts() is None:
        sys.exit("--battery: the battery gives no reading (plugged in, or no battery): unplug the computer and run again")
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    print(f"# {a.model} on {cpu}: {a.threads} thread(s), {a.rounds} rounds, {a.tokens} tokens greedy; load {open('/proc/loadavg').read().split()[:3]}", flush=True)
    f = lambda v, d=2: "not measured" if v is None else f"{v:.{d}f}"
    w = lambda v: "not measured" if v is None else f"{v:.2f} W"  # the unit only beside a number
    seen = lambda x: "" if not x["battery_readings"] else f" (mean of {x['battery_readings']['readings']} readings, {x['battery_readings']['changes']} changes)"
    rows = []
    for n in range(a.rounds):
        pair = [run(a, m) for m in (list(MODES) * 2)[n % len(MODES):][:len(MODES)]]
        if len({(x["text"], x["completion_tokens"]) for x in pair}) != 1:
            sys.exit(f"round {n + 1}: the answers differ, the energies are not comparable")
        rows += pair
        for x in pair:
            if n == 0 and x is pair[0]:
                print(heading(x), flush=True)
            print(f"round {n + 1} {x['mode']:>8}: read {x['prompt_tokens']} at {x['prompt_tps']:.2f} tok/s, wrote {x['completion_tokens']} at {x['eval_tps']:.2f} tok/s; "
                  f"package {w(x['package_w'])} (idle {w(x['idle']['package_w'])}), cores {w(x['cores_w'])}, battery {w(x['battery_w'])}{seen(x)}; card {f(x['gpu_percent'], 1)} % of the work; kernel {x['kernel']}; "
                  f"{f(x['temp_start_c'], 0)}→{f(x['temp_end_c'], 0)} °C", flush=True)
    med = lambda m, k: (lambda v: None if not v or None in v else statistics.median(v))([x[k] for x in rows if x["mode"] == m])
    print("\n| median | " + " | ".join(MODES) + " |\n|---|" + "---:|" * len(MODES))
    for label, k, d in [("prompt, tokens/s", "prompt_tps", 2), ("answer, tokens/s", "eval_tps", 2), ("package, W", "package_w", 2), ("CPU cores, W", "cores_w", 2),
                        ("GPU, % of the generation's work", "gpu_percent", 1),
                        ("J per prompt token", "joules_per_prompt_token", 2), ("J per answer token", "joules_per_eval_token", 2),
                        ("J per prompt token, above idle", "net_joules_per_prompt_token", 2), ("J per answer token, above idle", "net_joules_per_eval_token", 2),
                        ("whole computer, W (battery)", "battery_w", 2), ("whole computer, W above idle (battery)", "net_battery_w", 2),
                        ("whole computer, J per answer token, prompt included", "battery_j_per_answer_token", 2)]:
        print(f"| {label} | " + " | ".join(f(med(m, k), d) for m in MODES) + " |")
    for line in footer(rows):
        print(line)
    if a.json:
        a.json.write_text(json.dumps({"model": a.model, "cpu": cpu, "threads": a.threads, "rows": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
