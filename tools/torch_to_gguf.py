#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A PyTorch model written by tools/gguf_to_torch.py, back to a 1-bit GGUF: the way home after training.

    python3 tools/torch_to_gguf.py BASE.gguf DIR/model.safetensors OUT.gguf
    python3 tools/torch_to_gguf.py --self-test

BASE.gguf is the file the model came from. Its header (metadata, tokenizer, tensor names, shapes, types and offsets) is
copied byte for byte, and each tensor's data is written again from the safetensors file, in the type the header says:
  Q1_0  each 128 weights become one f16 scale and 128 bits. The scale is the mean of the 128 magnitudes, which is the
        scale with the least squared error for a sign code; a bit is set where the weight is not negative.
  F32, F16  copied (F16 → F32 is exact).
A model that was not changed comes back as the same bytes as BASE.gguf: every weight of a block is ±d, so the mean
magnitude is d again. That round trip is the test of both converters (`--self-test` on made blocks; on the real file,
compare the sha256 with BASE's).

After training this rounding is lossy, and it is the whole question: a low-rank update merged into ±d weights mostly
changes magnitudes, and only the signs and one scale per 128 weights survive. How much of the training survives is to be
measured by bankML on the file this writes, not assumed.

Needs numpy only."""
import argparse, hashlib, json, struct, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gguf_to_torch import BLOCK, F16, F32, Q1_0, QK, dequantize_q1_0, header, n_bytes, torch_name  # noqa: E402


def quantize_q1_0(w):
    """f32/f16 weights (a multiple of 128) → Q1_0 blocks. scale = mean |w| per block, rounded to f16; bit = w is not negative."""
    w = np.asarray(w, dtype=np.float32).reshape(-1, QK)
    d = np.abs(w).astype(np.float64).mean(axis=1).astype(np.float32).astype("<f2")  # float64 sum: exact for 128 equal magnitudes
    bits = ~np.signbit(w)
    out = np.empty((w.shape[0], BLOCK), dtype=np.uint8)
    out[:, :2] = d.view(np.uint8).reshape(-1, 2)
    out[:, 2:] = np.packbits(bits, axis=1, bitorder="little")
    return out.tobytes()


def safetensors_index(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        head = json.loads(f.read(n))
    head.pop("__metadata__", None)
    return head, 8 + n


def convert(base, st, out):
    kv, tensors, start = header(base)
    index, data_at = safetensors_index(st)
    sha, changed = hashlib.sha256(), 0
    with open(base, "rb") as b, open(st, "rb") as s, open(out, "wb") as o:
        head = b.read(start)
        o.write(head)
        sha.update(head)
        at = 0
        for t in sorted(tensors, key=lambda t: t["offset"]):
            if t["offset"] < at:
                raise SystemExit(f"{t['name']}: tensors overlap in {base}")
            pad = b"\0" * (t["offset"] - at)
            e = index.get(torch_name(t["name"]))
            if e is None:
                raise SystemExit(f"{t['name']}: {torch_name(t['name'])} is not in {st}")
            if e["shape"] != list(reversed(t["dims"])):
                raise SystemExit(f"{t['name']}: shape {e['shape']} in the model, {list(reversed(t['dims']))} in the GGUF")
            src = np.dtype({"F16": "<f2", "F32": "<f4"}[e["dtype"]])
            s.seek(data_at + e["data_offsets"][0])
            left = e["data_offsets"][1] - e["data_offsets"][0]
            step = src.itemsize * QK * 65536
            b.seek(start + t["offset"])
            same = True
            o.write(pad)
            sha.update(pad)
            while left:
                raw = s.read(min(step, left))
                left -= len(raw)
                w = np.frombuffer(raw, dtype=src)
                if t["type"] == Q1_0:
                    data = quantize_q1_0(w)
                elif t["type"] == F32:
                    data = w.astype("<f4").tobytes()
                elif t["type"] == F16:
                    data = w.astype("<f2").tobytes()
                else:
                    raise SystemExit(f"{t['name']}: ggml type {t['type']} is not written here")
                same &= b.read(len(data)) == data
                o.write(data)
                sha.update(data)
            changed += not same
            at = t["offset"] + n_bytes(t)
        rest = b.seek(0, 2) - (start + at)
        if rest:
            b.seek(start + at)
            tail = b.read(rest)
            o.write(tail)
            sha.update(tail)
    return {"out": str(out), "sha256": sha.hexdigest(), "tensors": len(tensors), "tensors_changed": changed}


def self_test():
    rng = np.random.default_rng(7)
    # blocks as a real file holds them: a positive f16 scale and any bits → weights → the same blocks again
    n = 4096
    blocks = rng.integers(0, 256, (n, BLOCK), dtype=np.uint8)
    scale = rng.uniform(1e-4, 2.0, n).astype("<f2")
    blocks[:, :2] = scale.view(np.uint8).reshape(-1, 2)
    raw = blocks.tobytes()
    assert quantize_q1_0(dequantize_q1_0(raw)) == raw, "the round trip of unchanged weights is not the identity"
    assert quantize_q1_0(dequantize_q1_0(raw).astype(np.float32)) == raw, "nor from f32"
    # changed weights: the scale is the mean magnitude, a bit is the sign
    w = np.zeros(QK, dtype=np.float32)
    w[:64], w[64:] = 0.25, -0.75
    q = np.frombuffer(quantize_q1_0(w), dtype=np.uint8)
    assert q[:2].view("<f2")[0] == 0.5 and bytes(q[2:10]) == b"\xff" * 8 and bytes(q[10:]) == b"\0" * 8, q
    # the scale it picks is the least-squares one: any other scale does worse
    v = rng.normal(0, 0.02, QK).astype(np.float32)
    d = float(np.frombuffer(quantize_q1_0(v), dtype="<f2", count=1)[0])
    err = lambda s: float(((v - np.where(np.signbit(v), -s, s)) ** 2).sum())  # noqa: E731
    assert err(d) <= err(d * 1.05) and err(d) <= err(d * 0.95)
    print("self-test: ok (4,096 blocks round-trip to the same bytes from f16 and from f32; the scale is the mean magnitude and the least-squares one)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("base", nargs="?", type=Path)
    ap.add_argument("safetensors", nargs="?", type=Path)
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not (a.base and a.safetensors and a.out):
        ap.error("BASE.gguf MODEL.safetensors OUT.gguf, or --self-test")
    print(json.dumps(convert(a.base, a.safetensors, a.out), indent=2))


if __name__ == "__main__":
    main()
