#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""A 1-bit Qwen3 GGUF (Bonsai) as a model PyTorch can load: config.json and model.safetensors, in transformers' Qwen3 names.

    python3 tools/gguf_to_torch.py .models/Bonsai-1.7B-Q1_0.gguf --list          # the header: metadata and every tensor
    python3 tools/gguf_to_torch.py .models/Bonsai-1.7B-Q1_0.gguf --out DIR       # DIR/config.json, DIR/model.safetensors
    python3 tools/gguf_to_torch.py --self-test                                   # the dequantizer on known blocks

What it writes is exact. A Q1_0 block is an f16 scale d and 128 bits; a weight is +d where its bit is set and -d where it
is not (bankML's `q1_0::dequantize_row`, ggml's `dequantize_row_q1_0`). Both values are f16 numbers, so the 1-bit tensors
are written as F16 with no rounding at all; F32 and F16 tensors are copied. The file is written a tensor at a time, so the
memory needed is the largest tensor's, not the model's.

What it does not give: the same arithmetic as bankML or llama.cpp. Their 1-bit product quantizes each activation row to
q8_0 first; PyTorch multiplies the floats. The two models have the same weights and close, not identical, logits. A model
trained on this one and written back to a GGUF has to be judged again by bankML itself.

Needs numpy; no torch, no transformers. The tokenizer is not written: it is Qwen3's (check the vocabulary against the
GGUF's `tokenizer.ggml.tokens`, which `--list` counts and `--out` saves as tokens.json for that check)."""
import argparse, hashlib, json, struct, sys
from pathlib import Path

import numpy as np

F32, F16, Q1_0 = 0, 1, 41
QK, BLOCK = 128, 18
TYPES = {F32: "F32", F16: "F16", Q1_0: "Q1_0"}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, path):
        self.f = open(path, "rb")

    def take(self, fmt):
        return struct.unpack(fmt, self.f.read(struct.calcsize(fmt)))[0]

    def string(self):
        return self.f.read(self.take("<Q")).decode("utf-8", "replace")

    def value(self, t):
        if t in SCALAR:
            return self.take(SCALAR[t])
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.take("<I"), self.take("<Q")
            return [self.value(et) for _ in range(n)]
        raise SystemExit(f"GGUF value type {t} is not known")


def header(path):
    """(metadata, tensors, data offset). A tensor: name, dims as GGUF stores them (columns first), type, offset."""
    r = Reader(path)
    if r.f.read(4) != b"GGUF":
        raise SystemExit(f"{path} is not a GGUF file")
    version, n_tensors, n_kv = r.take("<I"), r.take("<Q"), r.take("<Q")
    if version not in (2, 3):
        raise SystemExit(f"GGUF version {version} is not read here")
    kv = {}
    for _ in range(n_kv):
        k = r.string()
        kv[k] = r.value(r.take("<I"))
    tensors = []
    for _ in range(n_tensors):
        name = r.string()
        dims = [r.take("<Q") for _ in range(r.take("<I"))]
        tensors.append({"name": name, "dims": dims, "type": r.take("<I"), "offset": r.take("<Q")})
    align = int(kv.get("general.alignment", 32))
    start = (r.f.tell() + align - 1) // align * align
    r.f.close()
    return kv, tensors, start


def n_bytes(t):
    n = int(np.prod(t["dims"])) if t["dims"] else 1
    if t["type"] == F32:
        return 4 * n
    if t["type"] == F16:
        return 2 * n
    if t["type"] == Q1_0:
        if t["dims"][0] % QK:
            raise SystemExit(f"{t['name']}: {t['dims'][0]} columns is not a multiple of {QK}")
        return n // QK * BLOCK
    raise SystemExit(f"{t['name']}: ggml type {t['type']} is not converted here (F32, F16 and Q1_0 are)")


def dequantize_q1_0(raw):
    """Q1_0 blocks (bytes) → f16 weights, 128 a block: +d where the bit is set, -d where it is not. Exact."""
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK)
    d = b[:, :2].copy().view("<u2")  # (blocks, 1): the scale's f16 bits
    bits = np.unpackbits(b[:, 2:], axis=1, bitorder="little")  # weight j is bit j % 8 of byte j / 8
    # -d is d with the sign bit flipped: no float arithmetic, so no rounding and no NaN surprises
    return (d ^ np.where(bits == 1, 0, 0x8000).astype("<u2")).reshape(-1).view("<f2")


# GGUF name → transformers' Qwen3ForCausalLM name
LAYER = {"attn_q.weight": "self_attn.q_proj.weight", "attn_k.weight": "self_attn.k_proj.weight", "attn_v.weight": "self_attn.v_proj.weight",
         "attn_output.weight": "self_attn.o_proj.weight", "attn_q_norm.weight": "self_attn.q_norm.weight", "attn_k_norm.weight": "self_attn.k_norm.weight",
         "attn_norm.weight": "input_layernorm.weight", "ffn_norm.weight": "post_attention_layernorm.weight",
         "ffn_gate.weight": "mlp.gate_proj.weight", "ffn_up.weight": "mlp.up_proj.weight", "ffn_down.weight": "mlp.down_proj.weight"}
TOP = {"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight"}


def torch_name(name):
    if name in TOP:
        return TOP[name]
    p = name.split(".", 2)
    if len(p) == 3 and p[0] == "blk" and p[1].isdigit() and p[2] in LAYER:
        return f"model.layers.{p[1]}.{LAYER[p[2]]}"
    raise SystemExit(f"{name}: no transformers name is known for this tensor")


def config(kv, tensors):
    arch = kv.get("general.architecture")
    if arch != "qwen3":
        raise SystemExit(f"the architecture is {arch!r}; this converter writes Qwen3 only")
    g = lambda k: kv[f"qwen3.{k}"]  # noqa: E731
    names = {t["name"] for t in tensors}
    embd = next(t for t in tensors if t["name"] == "token_embd.weight")
    heads, hidden = int(g("attention.head_count")), int(g("embedding_length"))
    return {
        "architectures": ["Qwen3ForCausalLM"], "model_type": "qwen3", "torch_dtype": "float16",
        "vocab_size": int(embd["dims"][1]), "hidden_size": hidden, "intermediate_size": int(g("feed_forward_length")),
        "num_hidden_layers": int(g("block_count")), "num_attention_heads": heads,
        "num_key_value_heads": int(kv.get("qwen3.attention.head_count_kv", heads)),
        "head_dim": int(kv.get("qwen3.attention.key_length", hidden // heads)),
        "max_position_embeddings": int(g("context_length")), "rms_norm_eps": float(g("attention.layer_norm_rms_epsilon")),
        "rope_theta": float(kv.get("qwen3.rope.freq_base", 1e6)), "hidden_act": "silu", "attention_bias": False, "attention_dropout": 0.0,
        # with no output.weight in the file the head is the embedding matrix
        "tie_word_embeddings": "output.weight" not in names, "use_cache": True,
        "bos_token_id": kv.get("tokenizer.ggml.bos_token_id"), "eos_token_id": kv.get("tokenizer.ggml.eos_token_id"),
        "pad_token_id": kv.get("tokenizer.ggml.padding_token_id"),
    }


def convert(src, out):
    kv, tensors, start = header(src)
    cfg = config(kv, tensors)
    out.mkdir(parents=True, exist_ok=True)
    # safetensors: an 8-byte length, a JSON header (name → dtype, shape, byte range), then the data in that order
    plan, at = [], 0
    for t in tensors:
        dtype = "F32" if t["type"] == F32 else "F16"
        shape = list(reversed(t["dims"]))  # GGUF stores columns first; PyTorch rows first. The bytes are already row-major
        size = int(np.prod(shape)) * (4 if dtype == "F32" else 2)
        plan.append((t, torch_name(t["name"]), dtype, shape, at, at + size))
        at += size
    head = {name: {"dtype": dtype, "shape": shape, "data_offsets": [a, b]} for _, name, dtype, shape, a, b in plan}
    head["__metadata__"] = {"format": "pt", "source": Path(src).name, "converter": "bankML tools/gguf_to_torch.py",
                            "note": "Q1_0 tensors expanded to F16 exactly: +d or -d per bit"}
    hj = json.dumps(head, separators=(",", ":")).encode()
    hj += b" " * (-len(hj) % 8)
    sha, n_q1 = hashlib.sha256(), 0
    with open(src, "rb") as f, open(out / "model.safetensors", "wb") as o:
        for chunk in (struct.pack("<Q", len(hj)), hj):
            o.write(chunk)
            sha.update(chunk)
        for t, name, _, _, _, _ in plan:
            f.seek(start + t["offset"])
            left = n_bytes(t)
            step = BLOCK * 65536 if t["type"] == Q1_0 else 1 << 24  # 65,536 blocks at a time: 16 MB of f16 out
            while left:
                raw = f.read(min(step, left))
                if not raw:
                    raise SystemExit(f"{t['name']}: the file ends inside this tensor")
                left -= len(raw)
                data = dequantize_q1_0(raw).tobytes() if t["type"] == Q1_0 else raw
                o.write(data)
                sha.update(data)
            n_q1 += t["type"] == Q1_0
    (out / "config.json").write_text(json.dumps(cfg, indent=2) + "\n")
    if kv.get("tokenizer.chat_template"):
        (out / "chat_template.jinja").write_text(kv["tokenizer.chat_template"])
    toks = kv.get("tokenizer.ggml.tokens") or []
    (out / "tokens.json").write_text(json.dumps(toks, ensure_ascii=False) + "\n")
    record = {"source": Path(src).name, "tensors": len(plan), "q1_0_tensors": n_q1, "bytes": 8 + len(hj) + at, "sha256": sha.hexdigest(),
              "vocab": len(toks), "tie_word_embeddings": cfg["tie_word_embeddings"]}
    (out / "CONVERTED.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def self_test():
    # one block by hand: scale 0.5 (f16 0x3800), bits 0 and 9 set, the rest clear
    blk = bytearray(BLOCK)
    blk[0:2] = struct.pack("<H", 0x3800)
    blk[2], blk[3] = 0b0000_0001, 0b0000_0010
    w = dequantize_q1_0(bytes(blk))
    want = np.full(QK, -0.5, dtype="<f2")
    want[[0, 9]] = 0.5
    assert w.dtype == np.dtype("<f2") and np.array_equal(w, want), w[:12]
    # every scale's bits survive, the negative zero and a subnormal included, and so does a NaN payload
    rng = np.random.default_rng(1)
    raw = rng.integers(0, 256, BLOCK * 4096, dtype=np.uint8).tobytes()
    out = dequantize_q1_0(raw).view("<u2").reshape(-1, QK)
    b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, BLOCK)
    d = b[:, :2].copy().view("<u2")[:, 0]
    for i in (0, 1, 2047, 4095):
        for j in (0, 7, 8, 63, 127):
            bit = (b[i, 2 + j // 8] >> (j % 8)) & 1
            assert out[i, j] == (d[i] if bit else d[i] ^ 0x8000), (i, j)
    assert np.array_equal(out & 0x7FFF, np.repeat((d & 0x7FFF)[:, None], QK, axis=1))
    assert torch_name("blk.27.ffn_gate.weight") == "model.layers.27.mlp.gate_proj.weight" and torch_name("output_norm.weight") == "model.norm.weight"
    print("self-test: ok (one block by hand; 4,096 random blocks: every weight is its block's scale with the bit's sign)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", nargs="?", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    a = ap.parse_args()
    if a.self_test:
        return self_test()
    if not a.gguf:
        ap.error("a GGUF file, or --self-test")
    kv, tensors, start = header(a.gguf)
    if a.list or not a.out:
        for k, v in kv.items():
            print(f"{k} = {v if not isinstance(v, list) else f'[{len(v)} values]'}"[:150])
        for t in tensors:
            print(f"{t['name']:<32} {TYPES.get(t['type'], t['type']):<5} {'x'.join(map(str, reversed(t['dims']))):<14} → {torch_name(t['name'])}")
        f16 = sum(int(np.prod(t["dims"])) * (4 if t["type"] == F32 else 2) for t in tensors)
        print(f"# {len(tensors)} tensors, data at byte {start}; as safetensors: {f16 / 1e9:.2f} GB; config: {json.dumps(config(kv, tensors))}")
        return
    print(json.dumps(convert(a.gguf, a.out), indent=2))


if __name__ == "__main__":
    main()
