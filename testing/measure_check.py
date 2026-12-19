#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Are bankML's own measurements right? Each figure the engine reports is checked against something read outside it.

A fresh `bankml serve --native` answers a few greedy requests; this script, as the client, counts and times them itself:
  tokens    the prompt's tokens from the engine's own /apply-template and /tokenize; the answer's from its logprobs
            (one entry per token) and from max_tokens when the answer ends by length
  time      the request's wall clock, taken here, against prompt_ms + eval_ms; the rates against tokens over those times
  energy    the RAPL package counter read here just before and just after, against the engine's energy_j; the parts
            against the whole; joules per token against energy over tokens. Skipped, and said so, where the counter is unreadable
  cache     the same prompt again: all but one token cached, and the rate counted over the one computed
  power     /bankml/usage's package_watts against the counter read here over the same seconds
  memory    /bankml/usage's rss_bytes against /proc/PID/status
  totals    /bankml/metrics's sums against its own records
    python3 testing/measure_check.py [Bonsai-1.7B-Q1_0] [--threads 2] [--bin target/release/bankml]
Exit 0 when every check holds. Run it on a quiet machine: the energy and power checks compare two readings of one counter
taken a few milliseconds apart, and what else the computer does in between is in both."""
import argparse, json, os, subprocess, sys, time, urllib.request
from pathlib import Path

root = Path(__file__).resolve().parents[1]
LISTEN, ENGINE = "127.0.0.1:18341", "127.0.0.1:18342"
RAPL = Path("/sys/class/powercap/intel-rapl:0")
QUESTION = "In two sentences, say why a computer that measures itself should also say what it could not measure."
bad = 0


def check(what, ok, seen=""):
    global bad
    print(("ok    " if ok else "FAIL  ") + what + (f" — {seen}" if seen else ""), flush=True)
    bad += not ok


def skip(what, why):
    print(f"skip  {what} — {why}", flush=True)


def call(base, path, body=None, timeout=900):
    req = urllib.request.Request(f"http://{base}{path}", json.dumps(body).encode() if body is not None else None, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def rapl():
    try:
        return int((RAPL / "energy_uj").read_text()), int((RAPL / "max_energy_range_uj").read_text())
    except (OSError, ValueError):
        return None


def joules(a, b):
    return ((b[0] - a[0]) if b[0] >= a[0] else b[0] + a[1] - a[0]) / 1e6


def near(a, b, rel, floor=0.0):
    return abs(a - b) <= max(rel * max(abs(a), abs(b)), floor)


def ask(messages, n, **more):
    """One request, with the wall clock and the energy counter read here around it. Returns (response, record, seconds, joules)."""
    body = {"messages": messages, "max_tokens": n, "temperature": 0, "logprobs": True, **more}
    e0, t0 = rapl(), time.perf_counter()
    d = call(LISTEN, "/v1/chat/completions", body)
    secs, e1 = time.perf_counter() - t0, rapl()
    return d, call(LISTEN, "/bankml/metrics")["records"][-1], secs, (joules(e0, e1) if e0 and e1 else None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="Bonsai-1.7B-Q1_0")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--bin", type=Path, default=root / "target/release/bankml")
    a = ap.parse_args()
    fork = Path(os.environ.get("BANKML_FORKS", Path.home() / ".local/share/bankml/forks")) / f"{a.model}.gguf.FORK.json"
    env = {**os.environ, "BANKML_THREADS": str(a.threads), "BANKML_GPU": "off"}
    p = subprocess.Popen([str(a.bin), "serve", str(root / ".models" / f"{a.model}.gguf"), "--fork", str(fork), "--native", "--listen", LISTEN,
                          "--upstream", ENGINE, "--ctx", "2048"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env)
    try:
        for _ in range(1200):
            if p.poll() is not None:
                sys.exit(f"bankml serve stopped with {p.returncode}")
            try:
                call(LISTEN, "/bankml/usage", timeout=5)
                break
            except OSError:
                time.sleep(0.5)
        print(f"# {a.model}, {a.threads} thread(s), {subprocess.run([str(a.bin), 'version'], capture_output=True, text=True).stdout.strip()}; "
              f"load {open('/proc/loadavg').read().split()[:3]}; energy counter {'readable' if rapl() else 'not readable'}", flush=True)
        msgs = [{"role": "user", "content": QUESTION}]
        call(LISTEN, "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say ok."}], "max_tokens": 2, "temperature": 0})  # pages in

        # ── tokens ──
        prompt = call(ENGINE, "/apply-template", {"messages": msgs})["prompt"]
        want_in = len(call(ENGINE, "/tokenize", {"content": prompt, "add_special": False, "parse_special": True})["tokens"])
        N = 40
        d, r, secs, ej = ask(msgs, N, cache_prompt=False)
        u, ch = d["usage"], d["choices"][0]
        check("prompt tokens: the answer's usage, the engine's record and the tokenizer agree", u["prompt_tokens"] == r["prompt_tokens"] == want_in,
              f"usage {u['prompt_tokens']}, record {r['prompt_tokens']}, /tokenize {want_in}")
        entries = len((ch.get("logprobs") or {}).get("content") or [])
        check(f"an answer cut at max_tokens {N} counts exactly {N} generated tokens", ch["finish_reason"] == "length" and u["completion_tokens"] == r["completion_tokens"] == N,
              f"finish {ch['finish_reason']}, usage {u['completion_tokens']}, record {r['completion_tokens']}")
        check("one logprobs entry per generated token", entries == N, f"{entries} entries")
        check("with cache_prompt false nothing is counted as cached", r["cached_tokens"] == 0, f"cached {r['cached_tokens']}")

        # ── time ──
        inside = (r["prompt_ms"] + r["eval_ms"]) / 1e3
        check("prompt_ms + eval_ms fits inside the request's wall clock, within 5 % or 60 ms", 0 <= secs - inside <= max(0.05 * secs, 0.06),
              f"wall {secs * 1e3:.0f} ms, engine {inside * 1e3:.0f} ms, outside the engine {1e3 * (secs - inside):.0f} ms")
        check("prompt rate = computed prompt tokens over prompt_ms", near(r["prompt_tps"], (r["prompt_tokens"] - r["cached_tokens"]) / (r["prompt_ms"] / 1e3), 0.002),
              f"{r['prompt_tps']} tok/s")
        check("generation rate = generated tokens over eval_ms", near(r["eval_tps"], r["completion_tokens"] / (r["eval_ms"] / 1e3), 0.002), f"{r['eval_tps']} tok/s")
        check("the first token comes after the prompt is read and before the answer ends", r["prompt_ms"] <= r["ttft_ms"] <= r["prompt_ms"] + r["eval_ms"],
              f"prompt {r['prompt_ms']:.0f} ms, first token {r['ttft_ms']:.0f} ms, end {r['prompt_ms'] + r['eval_ms']:.0f} ms")

        # ── energy ──
        if ej is None or r["energy_j"] is None:
            (skip if ej is None and r["energy_j"] is None else check)("energy", "the package counter is not readable here (./install.sh power opens it)" if ej is None else False)
        else:
            check("the engine's energy is the counter's, read here around the request: no more, and within 5 % or 0.5 J less",
                  -0.02 <= ej - r["energy_j"] <= max(0.05 * ej, 0.5), f"here {ej:.2f} J over {secs:.2f} s, engine {r['energy_j']:.2f} J over {inside:.2f} s")
            check("reading + writing = the whole", near(r["prompt_j"] + r["eval_j"], r["energy_j"], 0.001, 0.002), f"{r['prompt_j']} + {r['eval_j']} vs {r['energy_j']}")
            check("J per token written = eval_j over generated tokens; J per token read = prompt_j over computed prompt tokens",
                  near(r["joules_per_eval_token"], r["eval_j"] / r["completion_tokens"], 0.002, 1e-4) and
                  near(r["joules_per_prompt_token"], r["prompt_j"] / (r["prompt_tokens"] - r["cached_tokens"]), 0.002, 1e-4),
                  f"{r['joules_per_eval_token']} and {r['joules_per_prompt_token']}")
            watts = r["energy_j"] / inside
            check("the answer's power is a laptop's or a server's, not a unit error (0.5 W to 500 W)", 0.5 < watts < 500, f"{watts:.1f} W")

        # ── an answer that ends by itself ──
        d2, r2, _, _ = ask([{"role": "user", "content": "Reply with the single word: yes"}], 64, cache_prompt=False)
        c2 = d2["choices"][0]
        if c2["finish_reason"] == "stop":
            text_tokens = len(call(ENGINE, "/tokenize", {"content": c2["message"]["content"], "add_special": False, "parse_special": False})["tokens"])
            n_lp = len((c2.get("logprobs") or {}).get("content") or [])
            check("an answer that ends by itself counts its end-of-turn token, as llama-server does",
                  r2["completion_tokens"] == d2["usage"]["completion_tokens"] and r2["completion_tokens"] - 1 in (text_tokens, n_lp),
                  f"counted {r2['completion_tokens']}; the text tokenizes to {text_tokens}; logprobs entries {n_lp}")
        else:
            skip("the end-of-turn token", f"the model did not stop within 64 tokens (finish {c2['finish_reason']})")

        # ── the cache ──
        ask(msgs, 4)
        d3, r3, _, _ = ask(msgs, 4)
        check("the same prompt again: all but one token cached", r3["cached_tokens"] == r3["prompt_tokens"] - 1 == want_in - 1, f"cached {r3['cached_tokens']} of {r3['prompt_tokens']}")
        check("and its prompt rate is counted over the one token computed, not the whole prompt",
              r3["prompt_tps"] is None or near(r3["prompt_tps"], 1 / (r3["prompt_ms"] / 1e3), 0.01, 0.5), f"{r3['prompt_tps']} tok/s over {r3['prompt_ms']} ms")
        pt = (d3["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
        check("the answer's usage says the same cached count", pt in (None, r3["cached_tokens"]), f"usage {pt}")

        # ── power now, and memory ──
        if rapl():
            time.sleep(2.5)  # past the cached snapshot; then read the counter here over the same idle seconds
            e0, t0 = rapl(), time.perf_counter()
            us = call(LISTEN, "/bankml/usage")
            time.sleep(2.0)
            mine = joules(e0, rapl()) / (time.perf_counter() - t0)
            check("package_watts at rest is the counter's rate, read here over the same seconds, within 35 % or 1.5 W",
                  us["package_watts"] is not None and near(us["package_watts"], mine, 0.35, 1.5), f"engine {us['package_watts']} W over {us['interval_ms']} ms, here {mine:.2f} W")
        else:
            us = call(LISTEN, "/bankml/usage")
            check("without a readable counter, power is null and the sensor says why", us["package_watts"] is None and us["package_sensor"] in ("locked", "none"),
                  f"{us['package_watts']}, {us['package_sensor']}")
        kb = next(int(l.split()[1]) for l in open(f"/proc/{p.pid}/status") if l.startswith("VmRSS"))
        mine_rss = kb * 1024
        engine_rss = next((x["rss_bytes"] for x in us["processes"] if x["pid"] == p.pid), None)
        check("rss_bytes is /proc's resident set for the engine's process, within 3 %", engine_rss is not None and near(engine_rss, mine_rss, 0.03),
              f"engine {engine_rss}, /proc {mine_rss}")

        # ── totals ──
        m = call(LISTEN, "/bankml/metrics")
        rs = m["records"]
        check("the totals are the records' sums", m["prompt_tokens"] == sum(x["prompt_tokens"] for x in rs) and m["completion_tokens"] == sum(x["completion_tokens"] for x in rs),
              f"in {m['prompt_tokens']}, out {m['completion_tokens']} over {len(rs)} records")
        computed = sum(x["prompt_tokens"] - x["cached_tokens"] for x in rs)
        check("the totals say how many prompt tokens were computed and how many came from the cache",
              m.get("computed_prompt_tokens") == computed and m.get("cached_tokens") == sum(x["cached_tokens"] for x in rs),
              f"computed {m.get('computed_prompt_tokens')} (records say {computed}), cached {m.get('cached_tokens')}")
        check("the totals count every answer since the engine started, past the 256 records kept",
              isinstance(m.get("since_start"), dict) and m["since_start"].get("completions") == len(rs) and m["since_start"].get("completion_tokens") == m["completion_tokens"],
              f"{m.get('since_start')}")
        if m["energy_j"] is not None:
            es = [x for x in rs if x["energy_j"] is not None]
            check("total J per token = measured energy over the tokens of the measured answers",
                  near(m["joules_per_token"], sum(x["energy_j"] for x in es) / sum(x["completion_tokens"] for x in es), 0.002, 1e-4), f"{m['joules_per_token']}")
    finally:
        p.terminate()
        p.wait(timeout=60)
    print(f"\n{'every check holds' if not bad else f'{bad} failed'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
