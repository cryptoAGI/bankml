#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run `bankml gpu --verify` on a GPU rented from Hugging Face Jobs, and keep the record.

    python3 tools/hf_gpu_job.py [--flavor t4-small] [--minutes 20] [--ref BRANCH] [--namespace NS] [--yes]

Without --yes nothing is rented: it prints the plan (the flavor, its price, the most the run can cost, the ref the
card builds) and exits. With --yes it starts one job on Hugging Face Jobs running hf/jobs/gpu-verify.sh in
ubuntu:24.04, follows its log, and writes it to testing/partial/<version>-hf-<flavor>.txt. The job is capped at
--minutes (Hugging Face stops it then), and Ctrl-C cancels it.

A vendor counts as supported only when such a record shows every kernel bit-exact (gpu/vendor.rs). The job builds
bankML from GitHub, so --ref must be pushed. Needs huggingface_hub and a token allowed to run Jobs (a PRO account,
or an organisation with credits; --namespace to bill an organisation). Exit code: the job's verify (0 verified,
2 a kernel differs, 3 no usable GPU), 1 for a refused plan, 6 when the job ended without a verdict.
"""
import argparse
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "hf" / "jobs" / "gpu-verify.sh"
HARDWARE_URL = "https://huggingface.co/api/jobs/hardware"
IMAGE = "ubuntu:24.04"
MAX_MINUTES = 120


def version() -> str:
    return re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M).group(1)


def price_per_minute(flavor: str) -> tuple[float, str]:
    """The flavor's price in US dollars per minute, and its name, from Hugging Face's public list."""
    req = urllib.request.Request(HARDWARE_URL, headers={"User-Agent": "bankml"})
    for it in json.load(urllib.request.urlopen(req, timeout=20)):
        if it.get("name") == flavor:
            acc = it.get("accelerator") or {}
            if acc.get("type") != "gpu":
                sys.exit(f"{flavor} has no GPU")
            if it.get("unitLabel") != "minute":
                sys.exit(f"{flavor}: priced per {it.get('unitLabel')}, not per minute; refusing to guess the cost")
            return float(it["unitCostUSD"]), f"{it.get('prettyName')} ({acc.get('quantity')}× {acc.get('model')}, {acc.get('vram')})"
    sys.exit(f"{flavor}: not in {HARDWARE_URL}")


def pushed(ref: str) -> bool:
    r = subprocess.run(["git", "ls-remote", "--exit-code", "origin", f"refs/heads/{ref}"], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--flavor", default="t4-small", help="a Hugging Face Jobs GPU flavor (bankml gpu --remote lists them)")
    ap.add_argument("--minutes", type=int, default=20, help=f"the job's time cap, 1–{MAX_MINUTES} (default 20)")
    ap.add_argument("--ref", default=None, help="the pushed branch the card builds (default: this checkout's branch)")
    ap.add_argument("--namespace", default=None, help="the account or organisation billed (default: the token's own)")
    ap.add_argument("--yes", action="store_true", help="rent the card; without it, only the plan is printed")
    a = ap.parse_args()
    if not 1 <= a.minutes <= MAX_MINUTES:
        sys.exit(f"--minutes must be 1–{MAX_MINUTES}")
    ref = a.ref or subprocess.run(["git", "branch", "--show-current"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    per_min, what = price_per_minute(a.flavor)
    ver = version()
    record = ROOT / "testing" / "partial" / f"{ver}-hf-{a.flavor}.txt"
    print(f"plan: bankml gpu --verify on {a.flavor} · {what}")
    print(f"      ${per_min * 60:.2f} per hour · capped at {a.minutes} min · at most ${per_min * a.minutes:.2f}")
    print(f"      builds github.com/cryptoAGI/bankml at {ref} in {IMAGE}; the record goes to {record.relative_to(ROOT)}")
    if not pushed(ref):
        print(f"refused: {ref} is not on origin; the card builds from GitHub, so push it first")
        return 1
    if not a.yes:
        print("nothing rented: add --yes to start the job")
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        sys.exit("huggingface_hub is needed: pip install huggingface_hub")
    api = HfApi()
    job = api.run_job(image=IMAGE, command=["bash", "-c", SCRIPT.read_text()], flavor=a.flavor, timeout=f"{a.minutes}m",
                      env={"BANKML_REF": ref, "NVIDIA_DRIVER_CAPABILITIES": "all"}, namespace=a.namespace,
                      labels={"bankml": ver, "purpose": "gpu-verify"})
    print(f"started job {job.id}: {job.url}")
    started, lines = time.time(), []
    try:
        for line in api.fetch_job_logs(job_id=job.id, namespace=a.namespace, follow=True):
            print(line, flush=True)
            lines.append(line)
    except KeyboardInterrupt:
        api.cancel_job(job_id=job.id, namespace=a.namespace)
        print(f"\ncancelled job {job.id}")
    info = api.inspect_job(job_id=job.id, namespace=a.namespace)
    minutes = (time.time() - started) / 60
    stage = getattr(info.status, "stage", info.status)
    verdict = next((int(m.group(1)) for l in reversed(lines) if (m := re.search(r"== done: verify exit (\d+)", l))), None)
    head = [f"bankML {ver}: `bankml gpu --verify` on a rented {a.flavor} · {what}",
            f"Hugging Face job {job.id} ({job.url}) · stage {stage} · about {minutes:.1f} min, about ${per_min * minutes:.2f}",
            f"ref {ref} · image {IMAGE} · script hf/jobs/gpu-verify.sh", ""]
    record.write_text("\n".join(head + lines) + "\n")
    print(f"record: {record.relative_to(ROOT)} · verify exit {verdict}")
    return 6 if verdict is None else verdict


if __name__ == "__main__":
    sys.exit(main())
