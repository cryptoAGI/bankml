#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Imprint a persona on a model with a LoRA adapter, mindXtrain's recipe, and measure it: recall before and after.

Written for Bonsai-1.7B expanded by tools/gguf_to_torch.py (the 1-bit weights frozen, a float adapter trained beside
them), and it runs the same on any causal model transformers loads, which is how it is tried on a CPU first.

    python3 bonsai_imprint.py --model DIR --script script.jsonl --out RUN [--tokenizer Qwen/Qwen3-1.7B]
                              [--bankml BIN --gguf BASE.gguf]     # first check the expanded model against bankML
                              [--merge]                           # also write RUN/merged/model.safetensors (F16)

Stages, each timed and written to RUN/record.json as it finishes:
  check    (with --bankml) bankML's own prompt and token ids for three questions; the model's greedy tokens against
           `bankml generate`. The two do not compute alike (bankML's 1-bit product rounds activations to q8_0), so the
           record says how many tokens agree before the first difference. It does not stop the run.
  before   the probes, on the model as it is
  train    every row whole (--seq-len 1024; mindXtrain's proof loop cuts rows at 128 tokens, which with a long system
           prompt leaves no answer to learn: the record counts rows cut). LoRA r 16, alpha 32 on q/k/v/o, AdamW 3e-4, cosine with 3 % warm-up, batch 1: mindXtrain's
           mindx_persona_imprint_local recipe; epochs by row count as mindXtrain's derive_training_params
  after    the same probes with the adapter
  merge    (with --merge) the adapter folded into the weights, written as F16 safetensors for tools/torch_to_gguf.py
The probes decode as mindXtrain's probe_recall does: greedy, repetition_penalty 1.3, no_repeat_ngram_size 3, with the
script's system turn. Scoring is mindXtrain's (score_imprint), run afterwards on RUN/record.json; nothing is scored here.

The script is chat JSONL as mindXtrain's author stage writes it: {"messages": [{"role", "content"}, …]} a line."""
import argparse, json, math, subprocess, time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

CHATML = ("{% for message in messages %}<|im_start|>{{ message['role'] }}\n{{ message['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def epochs_for(rows):  # mindxtrain.data.scripts.derive_training_params
    return (24, 1) if rows <= 8 else (16, 1) if rows <= 32 else (8, 1) if rows <= 128 else (4, 2) if rows <= 512 else (2, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tokenizer")
    ap.add_argument("--script", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--probes", type=int, default=4)
    ap.add_argument("--max-new", type=int, default=48)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--bankml")
    ap.add_argument("--gguf")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--bf16", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    # float32 holds every f16 weight exactly, so a tensor training did not touch goes back to its own 1-bit bytes;
    # bfloat16 would round every block's scale (--bf16, for a card short of memory)
    dtype = torch.bfloat16 if a.bf16 and dev == "cuda" else torch.float32
    rec = {"model": a.model, "device": dev, "dtype": str(dtype), "torch": torch.__version__,
           "card": torch.cuda.get_device_name(0) if dev == "cuda" else None, "stages": {}}

    def save():
        (a.out / "record.json").write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n")

    def stage(name, t0, **more):
        rec["stages"][name] = {"seconds": round(time.time() - t0, 2), **more}
        print(f"# {name}: {rec['stages'][name]['seconds']} s", flush=True)
        save()

    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(a.tokenizer or a.model, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tpl = Path(a.model) / "chat_template.jinja"
    if tpl.exists():
        tok.chat_template = tpl.read_text()  # the GGUF's own template
    elif getattr(tok, "chat_template", None) is None:
        tok.chat_template = CHATML
    model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="eager").to(dev)
    toks = Path(a.model) / "tokens.json"
    vocab_ok = None
    if toks.exists():  # the GGUF's vocabulary against the tokenizer's, id by id
        want = json.loads(toks.read_text())
        have = tok.convert_ids_to_tokens(list(range(len(want))))
        vocab_ok = sum(1 for w, h in zip(want, have) if h is not None and tok.convert_tokens_to_string([h]) == w or w == h)
    stage("load", t0, parameters=sum(p.numel() for p in model.parameters()), vocab_same=vocab_ok, vocab=len(tok))

    rows = [json.loads(l)["messages"] for l in a.script.read_text().splitlines() if l.strip()]
    system = next((m["content"] for m in rows[0] if m["role"] == "system"), None)
    inquiries = [next(m["content"] for m in r if m["role"] == "user") for r in rows][:a.probes]

    def chat(msgs, gen):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=gen)

    def greedy(ids, n, **kw):
        x = torch.tensor([ids], device=dev)
        with torch.no_grad():
            g = model.generate(input_ids=x, attention_mask=torch.ones_like(x), max_new_tokens=n, do_sample=False, pad_token_id=tok.pad_token_id, **kw)
        return g[0][len(ids):].tolist()

    def probe():
        out = []
        for q in inquiries:
            msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": q}]
            ids = tok(chat(msgs, True))["input_ids"]
            out.append(tok.decode(greedy(ids, a.max_new, repetition_penalty=1.3, no_repeat_ngram_size=3), skip_special_tokens=True).strip())
        return out

    if a.bankml and a.gguf:
        t0, checks = time.time(), []
        for q in ("What is the capital of France?", "Name three primary colours.", inquiries[0]):
            msgs = json.dumps([{"role": "user", "content": q}])
            run = lambda *c, inp: subprocess.run([a.bankml, *c], input=inp, capture_output=True, text=True, check=True).stdout  # noqa: E731
            prompt = run("chat-template", a.gguf, inp=msgs)
            try:
                prompt = json.loads(prompt).get("prompt", prompt)
            except (ValueError, AttributeError):
                pass
            ids = json.loads(run("tokenize", a.gguf, inp=prompt))
            ids = ids.get("tokens", ids) if isinstance(ids, dict) else ids
            mine = tok(prompt)["input_ids"]
            theirs = run("generate", a.gguf, "--max", "24", inp=msgs)  # messages: given text, generate wraps it as a user turn
            got = tok.decode(greedy(ids, 24), skip_special_tokens=False)
            same = 0
            for x, y in zip(got, theirs):
                if x != y:
                    break
                same += 1
            checks.append({"question": q, "prompt_ids_same_as_tokenizer": mine == ids, "torch": got, "bankml": theirs, "characters_same": same})
        stage("check", t0, answers=checks)

    t0 = time.time()
    rec["inquiries"], rec["before"] = inquiries, probe()
    stage("before", t0)

    from peft import LoraConfig, get_peft_model
    t0 = time.time()
    model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM"))
    train = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(train, lr=3e-4)
    epochs, accum = (a.epochs, 1) if a.epochs else epochs_for(len(rows))
    full = [len(tok(chat(r, False))["input_ids"]) for r in rows]
    data = [tok(chat(r, False), truncation=True, max_length=a.seq_len, return_tensors="pt")["input_ids"].to(dev) for r in rows]
    # a row cut short loses its end, which is the answer: the count is in the record
    rec["rows"] = {"count": len(rows), "longest_tokens": max(full), "cut_at": a.seq_len, "cut": sum(1 for n in full if n > a.seq_len)}
    total = math.ceil(epochs * len(data) / accum)
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm))))
    gen = torch.Generator().manual_seed(2048)
    model.train()
    losses, step = [], 0
    for ep in range(epochs):
        ep_loss = 0.0
        for n, i in enumerate(torch.randperm(len(data), generator=gen).tolist()):
            loss = model(input_ids=data[i], labels=data[i]).loss
            (loss / accum).backward()
            ep_loss += loss.item()
            if (n + 1) % accum == 0 or n + 1 == len(data):
                torch.nn.utils.clip_grad_norm_(train, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
        losses.append(round(ep_loss / len(data), 4))
        print(f"epoch {ep + 1}/{epochs}  loss {losses[-1]}  {time.time() - t0:.0f} s", flush=True)
        rec["losses"] = losses
        save()
    model.save_pretrained(str(a.out / "adapter"))
    secs = time.time() - t0
    stage("train", t0, rows=len(rows), epochs=epochs, steps=step, trainable_parameters=sum(p.numel() for p in train),
          tokens=sum(d.shape[1] for d in data) * epochs, seconds_per_step=round(secs / max(1, step), 4))

    t0 = time.time()
    model.eval()
    rec["after"] = probe()
    stage("after", t0)

    if a.merge:
        from safetensors.torch import save_file
        t0 = time.time()
        merged = model.merge_and_unload()
        sd = {k: v.to(torch.float32 if v.ndim == 1 else torch.float16).cpu().contiguous() for k, v in merged.state_dict().items()}
        if getattr(merged.config, "tie_word_embeddings", False):
            sd.pop("lm_head.weight", None)
        (a.out / "merged").mkdir(exist_ok=True)
        save_file(sd, str(a.out / "merged" / "model.safetensors"), metadata={"format": "pt"})
        stage("merge", t0, tensors=len(sd))
    print(json.dumps({k: v["seconds"] for k, v in rec["stages"].items()}))


if __name__ == "__main__":
    main()
