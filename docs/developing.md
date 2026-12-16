# Working on bankML: the layout, the build and the checks

## Build and verify

```sh
cargo build --release
cargo test --release                       # unit + end-to-end tests, offline

# the oracles and the A/B against llama.cpp's own kernels (needs the model files and the b11192 release):
#   models  → .models/  from huggingface.co/PYTHAI/Bonsai-8B-gguf-fork and PYTHAI/Ternary-Bonsai-8B-gguf-fork
#             (check each file's sha256 against the fork's FORK.json: `bankml pin FILE --fork FORK.json`)
#   release → llama-b11192-bin-ubuntu-x64.tar.gz, sha256 34cf6fa5de9da0db3932c78fe15fed2fbca17451e665dac0a4f6a3c8fc881ec7
python3 testing/ggml_oracle.py .models/Ternary-Bonsai-8B-Q2_0_g64.gguf /path/to/llama-b11192 .models/oracle-ternary
BANKML_GGML_LIB=/path/to/llama-b11192 cargo test --release -- --ignored --nocapture --test-threads=1

python3 testing/guard_agree.py target/release/bankml     # the Rust guard == the Python guard
target/release/bankml guard MODEL.gguf                 # play | refuse (with the reason) | need more
target/release/bankml verify MODEL.gguf --fork FORK.json --json   # guard, then the sha256 pin: one gate
```

What the gate runs, in order: [testing/README.md](../testing/README.md). What each oracle proves: [oracles.md](oracles.md).

## Layout

```
bankml/
├── install.sh   start here: installs, verifies and starts everything
├── bankML/      the Rust runtime (guard, pin, kernels, forward pass, bankml serve)
├── capi/        the C API: libbankml.so / libbankml.a and include/bankml.h (0.3.2)
├── sAGI/        Savante's UI (interact and view) and the model importer
├── docs/        usage, playback, technical report, performance, oracles, research
├── testing/     the release gate, the oracles and their records
├── tools/       bashmoji, the card renderers and the page audit (seo.py)
└── upstream/    the Q2_0 kernel offered to llama.cpp
```

| file | what |
|---|---|
| [`install.sh`](../install.sh) | the installer: check, build, engine, python, canon, model, start (and stop, status, voice) |
| [`tools/bashmoji.sh`](../tools/bashmoji.sh) | the installer's glyphs and colour, vendored from [cryptoAGI/bashmoji](https://github.com/cryptoAGI/bashmoji) |
| [`bankML/bankml.rs`](../bankML/bankml.rs) | the crate: the plan of record (header checklist), `guard`, `pin`, `verify`, `Receipt` |
| [`bankML/gguf.rs`](../bankML/gguf.rs) | header-only GGUF v3 parse, the guard, a read-only memory map |
| [`bankML/q1_0.rs`](../bankML/q1_0.rs) | the 1-bit kernel: dequantize, `q8_0` activations, scalar model, AVX2, decode and prefill |
| [`bankML/q2_0.rs`](../bankML/q2_0.rs) | the ternary kernel: the same, plus the per-token activation layout |
| [`bankML/sha256.rs`](../bankML/sha256.rs) | FIPS 180-4 SHA-256 and the `FORK.json` pin |
| [`bankML/par.rs`](../bankML/par.rs) | the thread pool and row scheduler (0.0.3) |
| [`bankML/serve.rs`](../bankML/serve.rs) | P0: the verified loopback gateway with receipts (0.0.6) |
| [`bankML/grammar.rs`](../bankML/grammar.rs) | O6 (0.3.3): llama.cpp's GBNF grammar engine, ported; llama-server's JSON-mode grammar and prefill (per template since 0.3.4); how a request's `response_format` / `grammar` / Ollama `format` resolve; JSON mode's content |
| [`bankML/f16.rs`](../bankML/f16.rs) | O3/O4 (0.3.4): F16 weights as ggml multiplies them — `ggml_vec_dot_f16` for one column, llamafile's tinyBLAS for two or more — scalar definitions and AVX2 + FMA + F16C paths with the same bits; the f16 helpers of flash attention |
| [`bankML/native.rs`](../bankML/native.rs), [`bankML/sampler.rs`](../bankML/sampler.rs) | the native engine behind `serve --native` and the C API, and llama-server's sampler chain (0.2.11; the penalties 0.3.6) |
| [`bankML/metrics.rs`](../bankML/metrics.rs), [`bankML/prompt_cache.rs`](../bankML/prompt_cache.rs) | bankML's own measurements at `GET /bankml/metrics` (0.3.7); llama-server's host prompt cache (0.3.8) |
| [`sAGI/console.py`](../sAGI/console.py) | unreleased (0.3.7): the bankML console, port 7875, loopback only — see [usage.md §6c](usage.md#6c-the-bankml-console-bankml-as-itself-037) |
| each module | one page each in [docs/modules/](modules/README.md): usage, why it is fast, limits |
| [`capi/`](../capi/) | the C API (0.3.2): `src/lib.rs` (open, chat, close, free, the log), `src/printf.rs` (the formatter behind the C-variadic `bankml_log`), `include/bankml.h` — see [CAPI.md](CAPI.md) |
| [`rust-toolchain.toml`](../rust-toolchain.toml) | the pinned toolchain, Rust 1.99.0 (C-variadic function definitions); rustup fetches it |
| [`sAGI/savante.py`](../sAGI/savante.py) | the Savante UI, interact mode (Gradio, loopback) |
| [`sAGI/view.py`](../sAGI/view.py) | the read-only view page for the LAN (standard library) |
| [`sAGI/agents.py`](../sAGI/agents.py) | custom agents: derive, edit, ledger; keccak256 and the doctrine root |
| [`sAGI/thot.py`](../sAGI/thot.py) | THOT manifests (`sagi.thot_manifest/1`), checked against the spec's test vectors |
| [`sAGI/connectors.py`](../sAGI/connectors.py) | PostgreSQL (pgvector / pgvectorscale): publish and load agents, verified |
| [`sAGI/models.py`](../sAGI/models.py) | the model importer: catalogue, Hugging Face, Ollama; sha256 pins; the carrier switch |
| [`sAGI/embed.py`](../sAGI/embed.py) | embeddings with bge-m3 (the model mindX uses) through the local Ollama — see [embedding.md](embedding.md) |
| [`sAGI/speak.py`](../sAGI/speak.py) | Savante's voice: rendering, the introduction and the reading, the exports |
| [`sAGI/chain.py`](../sAGI/chain.py) | iNFT: ABI, JSON-RPC, mint planning, simulation, unsigned transactions, devnet, load from a token |
| [`docs/usage.md`](usage.md) | the full guide: install, both modes, `.history`, receipts, the canon, troubleshooting |
| [`docs/playback.md`](playback.md) | new to Savante: her page, her card, listening to her |
| [`docs/embedding.md`](embedding.md) | the embedding model: why, how, the cache, the ranking, PostgreSQL, settings |
| [`docs/research.md`](research.md) | the state of the field and bankml's place in it, with links and papers |
| [`docs/oracles.md`](oracles.md) | every oracle bankml is checked against: what, how, where, and what it last found |
| [`docs/TODO.md`](TODO.md) | what comes next and what was rejected, each item with its source (research, KoboldCpp, vLLM, Rust, audits) |
| [`LICENSING.md`](../LICENSING.md) | the licence layers: `MIT OR Apache-2.0`, key handling `GPL-3.0-only`, AGPL walled off |
| [`bankML/sys.rs`](../bankML/sys.rs) | bankml's psutil: memory, cores, a process's resident memory and CPU time, from `/proc` (0.1.8) |
| [`testing/`](../testing/) | every test outside the modules: the release gate, the end-to-end CLI suite (`cli.rs`), the oracle generator (`ggml_oracle.py`), the guard agreement check and the Python guard it was ported from; [`testing/results/`](../testing/results/) holds each release's gate record — see [testing/README.md](../testing/README.md) |
| [`upstream/`](../upstream/) | the AVX2 `Q2_0` kernel prepared for llama.cpp, its bit-exact harness against the shipped library, and why ([upstream/README.md](../upstream/README.md)) |
| [`docs/cards/`](cards/) | the result cards above, drawn from the measured numbers |

Changes by release are in **[CHANGELOG.md](../CHANGELOG.md)**.
