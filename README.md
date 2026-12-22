<h1 align="center">bankML</h1>

<p align="center">
  <b>Verified low-bit inference for the CPU you already have.</b><br>
  A zero-dependency Rust runtime for 1-bit and ternary language models — bit-exact against llama.cpp, then faster.<br><br>
  <a href="https://github.com/Professor-Codephreak">Professor Codephreak</a> &middot; Gregory L. Magnusson &middot;
  <a href="https://github.com/cryptoAGI">cryptoAGI</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Rust-000000?style=flat-square&logo=rust&logoColor=white" alt="Rust">
  <img src="https://img.shields.io/badge/dependencies-0-56D364?style=flat-square" alt="zero dependencies">
  <img src="https://img.shields.io/badge/licence-MIT%20OR%20Apache--2.0-2563EB?style=flat-square" alt="MIT OR Apache-2.0">
  <img src="https://img.shields.io/badge/llama.cpp%20b11192-bit--exact-39D3C7?style=flat-square" alt="bit-exact vs llama.cpp b11192">
  <img src="https://img.shields.io/badge/ternary%20kernel-9.4%E2%80%9310.0%C3%97-D9A23A?style=flat-square" alt="ternary 9.4–10.0x">
  <img src="https://img.shields.io/badge/1--bit%20answers-2.2%E2%80%932.5%C3%97%200.4.6-5AD1FF?style=flat-square" alt="1-bit answers 2.2–2.5x faster than 0.4.6">
  <img src="https://img.shields.io/badge/status-0.5.2%20%C2%B7%20the%20card%20in%20the%20browser%2C%20tested%20and%20measured-F59E0B?style=flat-square" alt="status">
  <a href="https://github.com/cryptoAGI/bankml/releases/latest"><img src="https://img.shields.io/github/v/release/cryptoAGI/bankml?style=flat-square&label=release&color=0ECB81" alt="latest release"></a>
  <a href="https://deltaverse.pythai.net/bankml"><img src="https://img.shields.io/badge/read-why%20bankML-22D3EE?style=flat-square" alt="why bankML, on the web"></a>
</p>

**bankML runs 1-bit and ternary language models on an ordinary CPU and gives llama.cpp's answers, bit for bit.** It is one Rust
crate with no dependencies. It checks a model's sha256 before it answers, and puts a receipt on every answer.

## Why

An 8-billion-parameter model fits in 1.2 GB at one bit per weight, and in 2.3 GB at three values per weight. That is small enough
for a laptop. The ternary model gives the better answers, but llama.cpp b11192 has no vectorised x86 kernel for it. bankML has
one: the same bits, 9.4–10.0× faster per matrix. [The short version](docs/why-bankml.md) · [the full argument](docs/thesis.md) ·
[Savante reads the bankML thesis](https://rage.pythai.net/savante-reads-the-bankml-thesis/)

## Install and use

Linux, Rust 1.99+, Python 3.10+, a CPU with AVX2. Nothing needs sudo.

```sh
git clone https://github.com/cryptoAGI/bankml && cd bankml
./install.sh        # checks, builds, fetches and verifies Bonsai-8B, starts Savante on http://127.0.0.1:7873
```

Serve a model yourself, and ask it through OpenAI's API or Ollama's:

```sh
target/release/bankml serve .models/Bonsai-8B-Q1_0.gguf --fork FORK.json --native
curl -s 127.0.0.1:18093/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"max_tokens":32}'
```

[All six steps](docs/quickstart.md) · [the usage guide](docs/usage.md) · [servers and every setting](docs/install.md) ·
[in the browser, nothing to install](https://huggingface.co/spaces/PYTHAI/bankml) ·
[bankML UIF, the experimental interface](https://github.com/cryptoAGI/bankML-UIF) ([its Space](https://huggingface.co/spaces/PYTHAI/bankML-UIF))

## Results

Bonsai-8B, 1 bit per weight, on a Ryzen 3 3200U laptop without its GPU ([record](testing/partial/0.4.7-speed.txt)):

| | 0.4.6 | 0.4.7 |
|---|---:|---:|
| writing, 1 thread | 1.31 tokens/s | **3.09 tokens/s** |
| writing, 4 threads | 2.56 tokens/s | **6.38 tokens/s** |
| energy per written token, 1 thread | 4.56 J | **2.03 J** |

The faster kernel holds the 1-bit weights a second time, about 1.1 GB for the 8B.
[Every number and how it was measured](docs/PERFORMANCE.md) · [what it is checked against](docs/oracles.md)

## The three design goals

| goal | made testable as |
|---|---|
| **Optimization** | measured against llama.cpp's own kernels on the same bits, in one process — never quoted |
| **Succinct** | one crate, zero dependencies (SHA-256, GGUF parse, f16, memory map and every kernel are in-crate), one binary |
| **Verified response** | a model that cannot be verified does not answer: a header **guard**, a sha256 **pin** to the fork's provenance record, and an **oracle** that proves each kernel bit-exact against the compiled reference before its speed counts |

## What it does not do yet

Two architectures (Qwen3 and Llama) and three weight types (`Q1_0`, `Q2_0_g64`, F16); anything else is refused with the reason.
One conversation at a time. Receipts are not signed. Most speed figures come from one laptop.
[What is proven, every limit, and what comes next](docs/status.md)

## Documentation

| to… | read |
|---|---|
| use it | [quick start](docs/quickstart.md) · [usage](docs/usage.md) · [install and configure](docs/install.md) · [Savante](docs/savante.md) |
| connect to it | [Ollama's API](docs/OLLAMA.md) · [the C API](docs/CAPI.md) · [as a language model or agent](llms.txt) |
| understand it | [technical report](docs/TECHNICAL.md) · [thesis](docs/thesis.md) · [oracles](docs/oracles.md) · [performance](docs/PERFORMANCE.md) · [research](docs/research.md) |
| work on it | [layout, build and checks](docs/developing.md) · [each source file](docs/modules/README.md) · [tests and records](testing/README.md) · [what comes next](docs/TODO.md) |
| see what changed | [releases](docs/releases.md) · [changelog](CHANGELOG.md) |

[The map of every document](docs/index.md), also as [a website](https://cryptoagi.github.io/bankml/).

## Models

[PYTHAI/Bonsai-8B-gguf-fork](https://huggingface.co/PYTHAI/Bonsai-8B-gguf-fork) (1-bit, 1.16 GB) ·
[PYTHAI/Ternary-Bonsai-8B-gguf-fork](https://huggingface.co/PYTHAI/Ternary-Bonsai-8B-gguf-fork) (ternary, 2.31 GB) —
PrismML's Bonsai (Qwen3-8B dense), forked with provenance; Apache-2.0.

## Part of

[![mindX](https://img.shields.io/badge/mindX-56D364?style=flat-square&logoColor=black)](https://mindx.pythai.net)
[![sAGI](https://img.shields.io/badge/sAGI-6D28D9?style=flat-square&logoColor=white)](https://github.com/cryptoAGI/sagi)
[![Savante](https://img.shields.io/badge/Savante-D9A23A?style=flat-square&logoColor=black)](https://huggingface.co/spaces/PYTHAI/savante)
[![minaiml](https://img.shields.io/badge/minaiml-39D3C7?style=flat-square&logoColor=black)](https://github.com/minaiml)
[![DeltaVerse](https://img.shields.io/badge/DeltaVerse-5AD1FF?style=flat-square&logoColor=black)](https://deltaverse.pythai.net)

## Licence

**`MIT OR Apache-2.0`**, at your option ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)): open source, do
what you want with it, rights preserved. Key handling, when bankml has any, is `GPL-3.0-only` so no black-box
modification of it can ship; AGPL-derived code, if ever used, stays walled off under AGPL. The layers and rules are in
**[LICENSING.md](LICENSING.md)**. © 2026 Professor Codephreak and Gregory L. Magnusson, cryptoAGI.
