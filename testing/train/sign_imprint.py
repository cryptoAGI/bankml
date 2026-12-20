#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Train a 1-bit model's sign bits directly (straight-through estimator), so the training is what the 1-bit file holds.
Each attention projection keeps its own magnitudes (the block scales, untouched); what is trained is a latent value per
weight whose sign is the bit. Forward: magnitude * sign(latent); backward: the gradient passes straight to the latent.
--model is the directory tools/gguf_to_torch.py wrote; --out/merged goes back through tools/torch_to_gguf.py. Needs a CUDA
card, torch and transformers. The rate matters: at 0.005 no bit flipped in four epochs, at 0.03 the imprint took
(testing/partial/0.5.0-savante-bonsai.txt).
usage: sign_imprint.py --model DIR --tokenizer ID --script script.jsonl --out DIR [--epochs N] [--lr F]"""
import argparse, json, math, time
from pathlib import Path

import torch
from torch.nn.utils import parametrize
from transformers import AutoModelForCausalLM, AutoTokenizer

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj")


class Sign(torch.nn.Module):
    def __init__(self, mag):
        super().__init__()
        self.register_buffer("mag", mag, persistent=False)

    def forward(self, u):
        s = torch.where(u >= 0, 1.0, -1.0).to(u.dtype)
        return self.mag * (s + u - u.detach())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tokenizer"); ap.add_argument("--script", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=3e-2); ap.add_argument("--max-new", type=int, default=48)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cuda"
    rec = {"method": "sign bits by straight-through estimator", "targets": TARGETS, "lr": a.lr, "epochs": a.epochs}
    save = lambda: (a.out / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")  # noqa: E731
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model, use_fast=True)
    tok.chat_template = (Path(a.model) / "chat_template.jinja").read_text()
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev)
    for p in model.parameters():
        p.requires_grad_(False)

    rows = [json.loads(l)["messages"] for l in a.script.read_text().splitlines() if l.strip()]
    system = next(m["content"] for m in rows[0] if m["role"] == "system")
    bare = [[m for m in r if m["role"] != "system"] for r in rows]  # the same rows without the system prompt
    qs = [next(m["content"] for m in r if m["role"] == "user") for r in rows]
    chat = lambda msgs, gen: tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)  # noqa: E731

    def probe(with_system):
        out = []
        for q in (qs[0], qs[1], qs[2], qs[3]):
            msgs = ([{"role": "system", "content": system}] if with_system else []) + [{"role": "user", "content": q}]
            x = torch.tensor([tok(chat(msgs, True))["input_ids"]], device=dev)
            with torch.no_grad():
                g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=a.max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            out.append(tok.decode(g[0][x.shape[1]:], skip_special_tokens=True).strip())
        return out

    model.eval()
    rec["before"] = {"with_system": probe(True), "without_system": probe(False)}
    save(); print("before:", json.dumps(rec["before"], ensure_ascii=False)[:600], flush=True)

    mods, sign0 = [], []
    for name, m in model.named_modules():
        if name.split(".")[-1] in TARGETS and isinstance(m, torch.nn.Linear):
            w = m.weight.data
            sign0.append(w >= 0)
            m.weight = torch.nn.Parameter(torch.where(w >= 0, 1.0, -1.0).to(w.dtype))
            parametrize.register_parametrization(m, "weight", Sign(w.abs()), unsafe=True)
            mods.append(m)
    train = [m.parametrizations.weight.original for m in mods]
    nbits = sum(p.numel() for p in train)
    rec["tensors"], rec["bits_trained"] = len(mods), nbits

    def flipped():
        return sum(int(((p.data >= 0) != s).sum()) for p, s in zip(train, sign0))

    def encode(r):  # the loss is on the answer only
        ids = tok(chat(r, False), return_tensors="pt")["input_ids"]
        n = len(tok(chat(r[:-1], True))["input_ids"])
        lab = ids.clone(); lab[:, :n] = -100
        return ids.to(dev), lab.to(dev)
    data = [encode(r) for r in rows + bare]
    opt = torch.optim.Adam(train, lr=a.lr)
    total = a.epochs * len(data); warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(2048)
    t0, rec["losses"], rec["flipped"] = time.time(), [], []
    model.train()
    for ep in range(a.epochs):
        tot = 0.0
        for i in torch.randperm(len(data), generator=gen).tolist():
            loss = model(input_ids=data[i][0], labels=data[i][1]).loss
            loss.backward(); tot += loss.item()
            torch.nn.utils.clip_grad_norm_(train, 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                for p in train:
                    p.clamp_(-1.0, 1.0)
        rec["losses"].append(round(tot / len(data), 4)); rec["flipped"].append(flipped())
        print(f"epoch {ep + 1}/{a.epochs}  loss {rec['losses'][-1]}  bits flipped {rec['flipped'][-1]} of {nbits} ({100 * rec['flipped'][-1] / nbits:.3f} %)  {time.time() - t0:.0f} s", flush=True)
        save()
    rec["train_seconds"] = round(time.time() - t0, 1)
    for m in mods:
        parametrize.remove_parametrizations(m, "weight", leave_parametrized=True)  # weight = magnitude * sign: a 1-bit tensor
    model.eval()
    rec["after"] = {"with_system": probe(True), "without_system": probe(False)}
    save(); print("after:", json.dumps(rec["after"], ensure_ascii=False)[:900], flush=True)
    from safetensors.torch import save_file
    sd = {k: v.to(torch.float32 if v.ndim == 1 else torch.float16).cpu().contiguous() for k, v in model.state_dict().items()}
    if getattr(model.config, "tie_word_embeddings", False):
        sd.pop("lm_head.weight", None)
    (a.out / "merged").mkdir(exist_ok=True)
    save_file(sd, str(a.out / "merged" / "model.safetensors"), metadata={"format": "pt"})
    print("saved", len(sd), "tensors", flush=True)


if __name__ == "__main__":
    main()
