# The map of bankML's documentation

Every page, and what it is for. New here? Read [why bankML](why-bankml.md), then the [quick start](quickstart.md). The same pages are
[a website](https://cryptoagi.github.io/bankml/), at the latest release.

## Start

| page | what it covers |
|---|---|
| [why-bankml.md](why-bankml.md) | the short, plain version: what bankML is good for, how Rust makes it fast, where it is going |
| [quickstart.md](quickstart.md) | install and use in six steps, from a fresh machine to verified answers |
| [playback.md](playback.md) | new to Savante: her page, her card, listening to her |

## Use

| page | what it covers |
|---|---|
| [usage.md](usage.md) | the full guide: both modes, models, `.history`, receipts, settings, troubleshooting |
| [install.md](install.md) | servers and production: every `install.sh` option, flag and environment variable, tuning, a systemd unit, security |
| [savante.md](savante.md) | Savante, the agent bankML runs: her tabs, memory, agents, models, voice, and the read-only page for your network |
| [embedding.md](embedding.md) | search by meaning with bge-m3: the cache, the ranking, PostgreSQL |
| [substrate.md](substrate.md) | bankML.substrate: the drawing under the console that shows what the engine is doing |

## Connect

| page | what it covers |
|---|---|
| [OLLAMA.md](OLLAMA.md) | Ollama's API on bankML, and what mindX asks of Ollama against what bankML does |
| [CAPI.md](CAPI.md) | `libbankml` and `bankml.h`, for C, C++, Python, Go or Swift programs |
| [huggingface.md](huggingface.md) | the GPUs Hugging Face rents, and how bankML treats them |
| [llms.txt](llms.txt) | a tested method for a language model or agent to install and use bankML |

## Understand

| page | what it covers |
|---|---|
| [TECHNICAL.md](TECHNICAL.md) | the technical report: design, method, proofs, literature, and the authors' Thesis |
| [thesis.md](thesis.md) | the argument in full: exact and precise first, then efficient and optimized |
| [thesis/llms.txt](thesis/llms.txt) | the thesis for language models: claim, terms, propositions, limits, citation |
| [oracles.md](oracles.md) | everything bankML is checked against: what, how, where, and what it last found |
| [webgpu.md](webgpu.md) | WebGPU as bankML uses it: finding a card with no setting taking part, what an adapter says of itself, what a card must have, the same bits in WGSL, with sources |
| [PERFORMANCE.md](PERFORMANCE.md) | every speed and energy figure, with the machine and the command behind it |
| [research.md](research.md) | the field, with papers: Rust engines, 1-bit and ternary kernels, verifiable inference |
| [nvidia-thrust.md](nvidia-thrust.md) | where NVIDIA Thrust could and could not speed up bankML and browseML |

## State and history

| page | what it covers |
|---|---|
| [status.md](status.md) | what is proven, every limit, the conditions for 1.0, and the work phase by phase |
| [releases.md](releases.md) | what each version brought, newest first |
| [report-0.4.91.md](report-0.4.91.md) | 0.4.91 in summary: what it brought, how it was checked, its limitations, a review of the roadmap and the approach to 0.5.0 |
| [TODO.md](TODO.md) | what comes next, and what was rejected and why |
| [BUILD_HISTORY.md](BUILD_HISTORY.md) | how each phase was built, with its evidence |
| [cards/](cards/) | the speed and proof cards, drawn from gate records by [`tools/cards.py`](../tools/cards.py) |

## Work on the code

| page | what it covers |
|---|---|
| [developing.md](developing.md) | the repository's layout, building by hand, running the oracles |
| [modules/README.md](modules/README.md) | the path of a request through the code, and how the module pages are written |
| [../testing/README.md](../testing/README.md) | every test, the release gate's stages, and [the records](../testing/results/) |

### One page for each source file

| page | code | what it covers |
|---|---|---|
| **The gate** | | |
| [bankml](modules/bankml.md) | [`bankml.rs`](../bankML/bankml.rs) | the crate root: `verify` (guard, then pin), `Verified`, the ggml types, the log sink |
| [gguf](modules/gguf.md) | [`gguf.rs`](../bankML/gguf.rs) | the GGUF header parser, the guard (`play \| refuse \| need_more`), `Mmap` |
| [sha256](modules/sha256.md) | [`sha256.rs`](../bankML/sha256.rs) | FIPS 180-4 sha256 with SHA-NI, the `FORK.json` pin |
| **The arithmetic** | | |
| [q1_0](modules/q1_0.md) | [`q1_0.rs`](../bankML/q1_0.rs) | ggml's 1-bit format and its product, bit-exact, AVX2 |
| [q1_0_panel](modules/q1_0_panel.md) | [`q1_0_panel.rs`](../bankML/q1_0_panel.rs) | the 1-bit prefill kernel: integer sums where they are exact, ggml's bits |
| [q1_0_lut](modules/q1_0_lut.md) | [`q1_0_lut.rs`](../bankML/q1_0_lut.rs) | the 1-bit kernel by table lookup over packed rows, for answers and prompts: ggml's bits |
| [q2_0](modules/q2_0.md) | [`q2_0.rs`](../bankML/q2_0.rs) | ggml's ternary format, and the kernel llama.cpp lacks on x86 (~9–10×) |
| [f16](modules/f16.md) | [`f16.rs`](../bankML/f16.rs) | ggml's two F16 products, chosen by shape as ggml chooses them |
| [par](modules/par.md) | [`par.rs`](../bankML/par.rs) | the zero-dependency thread pool; bits independent of thread count |
| [gpu](modules/gpu.md) | [`gpu/`](../bankML/gpu/) | Vulkan through dlopen, bankML's own SPIR-V, a verified card's share of the rows |
| [sys](modules/sys.md) | [`sys.rs`](../bankML/sys.rs) | machine facts and the process's usage (`bankml usage`, `/bankml/usage`): CPU, memory, GPU busy and memory, package power |
| [metrics](modules/metrics.md) | [`metrics.rs`](../bankML/metrics.rs) | bankML's own measurements of its answers: TTFT, pp and tg tokens/s, energy per token (`/bankml/metrics`) |
| **The model** | | |
| [forward](modules/forward.md) | [`forward.rs`](../bankML/forward.rs) | the Qwen3 and Llama graphs, the KV cache (f16, or q8_0 with llama.cpp's rotation, 0.4.0), ggml's three attention kernels |
| [tokenizer](modules/tokenizer.md) | [`tokenizer.rs`](../bankML/tokenizer.rs), [`unicode_letters.rs`](../bankML/unicode_letters.rs) | llama.cpp's tokenizer and pre-tokenizers |
| [chat](modules/chat.md) | [`chat.rs`](../bankML/chat.rs) | the chat templates, byte-identical, chosen by the template's sha |
| **The answer** | | |
| [sampler](modules/sampler.md) | [`sampler.rs`](../bankML/sampler.rs) | llama-server's whole default sampler chain (0.3.7), same seed same tokens |
| [grammar](modules/grammar.md) | [`grammar.rs`](../bankML/grammar.rs) | llama.cpp's GBNF engine, JSON mode and the content rule; the vocabulary trie (0.4.0) |
| [schema](modules/schema.md) | [`schema.rs`](../bankML/schema.rs) | `json_schema_to_grammar` and the chat wrapping, per template |
| **Serving** | | |
| [native](modules/native.md) | [`native.rs`](../bankML/native.rs) | the engine: the slot and prompt cache, the registry, one resident model |
| [prompt_cache](modules/prompt_cache.md) | [`prompt_cache.rs`](../bankML/prompt_cache.rs) | llama-server's host prompt cache: interleaved conversations each find their prefix again (0.3.8) |
| [serve](modules/serve.md) | [`serve.rs`](../bankML/serve.rs) | the gateway: OpenAI's API, receipts, the loopback rules |
| [ollama](modules/ollama.md) | [`ollama.rs`](../bankML/ollama.rs) | Ollama's API, natively |
| [create](modules/create.md) | [`create.rs`](../bankML/create.rs) | `bankml create`: Modelfiles as verified layers over pinned models |
| [convert](modules/convert.md) | [`convert.rs`](../bankML/convert.rs) | `bankml convert`: safetensors → GGUF, byte-identical to llama.cpp's converter |
| [main](modules/main.md) | [`main.rs`](../bankML/main.rs) | the `bankml` command line |
| [capi](modules/capi.md) | [`capi/`](../capi/) | `libbankml` and the printf-style log; the full reference is [../CAPI.md](CAPI.md) |
| **Training** | | |
| [train](modules/train.md) | [`train/`](../bankML/train/) | mindXtrain's author and score stages, identical to its Python |
| **The console** | | |
| [console](modules/console.md) | [`sAGI/console.py`](../sAGI/console.py) | bankML as itself: five tabs (Ask, Admin, Receipts, Logs, Diagnostics), the measured SELF block, traces |
| [selfsearch](modules/selfsearch.md) | [`sAGI/selfsearch.py`](../sAGI/selfsearch.py) | RAGE over bankML itself: code, docs, personas (mindx.persona), logs, .memory, .history, gitmind ledgers — BM25 + bge-m3, RRF |
| **Savante** | | |
| [calc](modules/calc.md) | [`sAGI/calc.py`](../sAGI/calc.py) | the calculator: exact arithmetic, in a panel and inside every question |

## Outside this folder

| page | what it covers |
|---|---|
| [CHANGELOG.md](../CHANGELOG.md) | every change, by release |
| [LICENSING.md](../LICENSING.md) | `MIT OR Apache-2.0`, and `GPL-3.0-only` for key handling |
| [upstream/README.md](../upstream/README.md) | the ternary kernel prepared for llama.cpp |
| [the project skill](../.claude/skills/bankml/SKILL.md) | working on bankML with Claude Code: the file map, the release routine, the pitfalls |

**Related: mindXtrain** — the framework that trains mindX's own models (`mindx-genN`): its home is
[huggingface.co/PYTHAI/mindXtrain](https://huggingface.co/PYTHAI/mindXtrain), its archived source
[github.com/Professor-Codephreak/mindXtrain](https://github.com/Professor-Codephreak/mindXtrain). bankML's `train/`
ports two of its stages (author: `mindxtrain/data/scripts.py`; score: the lexical path of `mindxtrain/eval/imprint.py`),
each identical to mindXtrain's Python by an oracle. For mindX, `bankml convert` and `bankml create` (0.3.5) replace
mindXtrain's `serve --to ollama` path: the merged safetensors become a pinned GGUF and the persona a verified layer.
mindXtrain's bankml backend module (`serve --to bankml`, `imprint-bankml`) is proposed on its side
([discussion #1](https://huggingface.co/PYTHAI/mindXtrain/discussions/1)); it is not part of this repository.
