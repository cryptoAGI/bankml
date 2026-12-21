# Releases

What each version brought, newest first. The full detail is in the [changelog](../CHANGELOG.md); what passed is in each
release's [gate record](../testing/results/).

## The recent ones in short

**Latest release: [v0.5.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.2)** (2026-12-20, [record](../testing/results/0.5.2.txt)):
**the card test shows and measures what it ran.** Its result sits under the button with what each case took and the rate held
against one token; the card is found with no setting taking part; the test's energy was read at the processor's counter on the
test machine; [webgpu.md](webgpu.md) is the reference. Page files and documents only. All 71 gate stages passed ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.5.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.1)** (2026-12-20, [record](../testing/results/0.5.1.txt)):
**the graphics card in the browser.** bankML's 1-bit kernel as a WebGPU and a WebGL 2 shader gives the CPU kernel's bits on
12,264 of 12,264 rows on the card tried; the Space tests a visitor's own card with it, and browseML gives a card that passed a
share of the rows, counted in every answer. No gain is claimed: on the Radeon Vega 3 speed and joules per token stayed within
the spread. All 71 gate stages passed ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.5.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.0)** (2026-12-19, [record](../testing/results/0.5.0.txt)):
**the hardware milestone opens.** bankML's 1-bit kernel met its first card that is not the laptop's, an NVIDIA RTX 4090 through
CUDA, and gave the CPU kernel's bits on 1,400,832 of 1,400,832 rows; its own measurements are checked from outside, and a
reading that is missing says why. No answer was generated on the card yet. All 71 gate stages passed ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.93](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.93)** (2026-12-18, [record](../testing/results/0.4.93.txt)):
**text becomes tokens 3–4× faster, with the same ids**, so a long prompt starts sooner; with 0.4.92 (never tagged), the console's Send
button is never covered, on any screen. All 71 gate stages passed ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.91](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.91)** (2026-12-17, [record](../testing/results/0.4.91.txt)):
**a Power card: what each answer cost**, reading and writing apart, in joules, watts and joules per token, against your usual; a missing
reading says why. Buttons go down when pressed. The graphics chip bit-exact and 19 oracles passed again ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.9](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.9)** (2026-12-16, [record](../testing/results/0.4.9.txt)):
**a container's or a systemd unit's memory cap counts.** In 1,000 MB, 0.4.8 was killed before Bonsai-8B answered; 0.4.9 answers, slowly
([check](../testing/partial/0.4.9-memory-cap.txt)). Where there is room, answers are as fast as before ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.8](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.8)** (2026-12-16, [record](../testing/results/0.4.8.txt)):
**each answer says what the graphics card and the kernel really did**, and `BANKML_GPU_FORCE=on` makes the card work so it can be
measured. Answers are as fast as 0.4.7's. On the test laptop the card slowed Bonsai-1.7B down when made to help
([check](../testing/partial/0.4.8-gpu-check.txt)). The README fits on one page ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.7](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.7)** (2026-12-15, [record](../testing/results/0.4.7.txt)), with 0.4.5 and 0.4.6:
**1-bit answers 2.2–2.5× faster than 0.4.6, the same bits** — Bonsai-8B on the laptop's one thread 1.31 → 3.09 tokens/s, on four
2.56 → 6.38, at 2.0 J per answer token where it was 4.6 ([speed record](../testing/partial/0.4.7-speed.txt)). It keeps a second copy of the
1-bit weights in memory (about 1.1 GB for the 8B; `BANKML_PACK=off` turns it off). With it: energy split into prompt and answer, on
every receipt, and the knowledge base published to PostgreSQL without re-embedding ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.4)** (2026-10-15, [record](../testing/results/0.4.4.txt)):
**`.memory` keeps its versions** — every add, remove and restore a commit in a private repository of its own, any
version restored from the tab, and the vendored gitmind recording each change in its ledger, with no backup sources:
`.memory` never leaves the laptop ([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.3)** (2026-10-09, [record](../testing/results/0.4.3.txt)):
**browseML** — bankML's own engine compiled to WebAssembly, verified and with a receipt in the visitor's browser,
identical to llama-server b11192 on 9 of 9 answers (threads and relaxed SIMD, exact where they run); the console's
first answer from a warm persona prefix; `.context`, so bankML and Savante know their own code
([CHANGELOG](../CHANGELOG.md)).

**Before it: [v0.4.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.2)** (2026-10-08): logprobs on Ollama's API with llama-server b11192's numbers, receipts that hash them (`logprobs_sha256`), `max_tokens: 0`
as llama-server answers it, a request whose client has gone stopped, ternary on the GPU bit-exact, CI on ARM, one
theme with a dark-mode switch for the console and Savante, Savante's exact calculator, `install.sh restart`
([CHANGELOG](../CHANGELOG.md)).

**The milestone: [v0.4.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.0) — native serving
complete** (2026-10-07; every stage of the gate passed, [record](../testing/results/0.4.0.txt)). Everything Savante and
mindX ask of llama-server is answered by bankML's own engine, identical to llama-server b11192:
- **1-bit decode at least at llama-server's speed.** The pinned 8B A/B: 3 of 3 rounds, median 2.02 against 0.77
  tokens/s under the same load, every answer identical
  ([the test, with the machine's load](PERFORMANCE.md#1-bit-decode-against-llama-server-040)). So `auto` now
  takes the 1-bit files as well as the ternary ones.
- **A q8_0 KV cache** with llama.cpp's Hadamard rotation (53 % of the memory, 6 / 6), and the grammar mask 13× faster.
- **The serving contract:** the context limit, slots, a prompt cache for conversations that take turns, and
  logprobs, all identical to llama-server.
- **It shows its work:**
  - a status page on the engine's own address;
  - the console's ultimate-input-field landing, and its Engine, Diagnostics and Thesis tabs;
  - `scientific.diagnostic`: 32 / 32 tokens bit-equal to 18 decimals.
- **The kernels at three threads:** 1-bit 1.02× and ternary 8.9× ggml b11192's own.

## State by version

**[v0.5.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.2) is the latest release** (gate passed, every stage): the third of the hardware milestone, which [v0.5.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.0) opened. Before them,
[v0.4.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.0) was the milestone: native serving complete. What comes next is in [TODO.md](TODO.md).

| release | state | what it brings |
|---|---|---|
| **0.3.7** | **released** 2026-10-06 | llama-server's whole default sampler chain (DRY, XTC, top-n-σ, typical-p, dynamic temperature); bankML measures itself (time to first token, tokens/s, energy); a GPU limiter; the bankML console |
| **0.3.8** | **released** 2026-10-06 | llama-server's behaviour at the context limit; slots saved and restored; a host prompt cache, so conversations taking turns keep their context; logprobs, streamed or not; the plain-language [why-bankml.md](why-bankml.md) |
| **0.4.0** | **released** 2026-10-07 — the milestone | native serving complete: everything Savante and mindX ask of llama-server, with bankML's own engine chosen by default for 1-bit and ternary models ([TODO.md](TODO.md)); with it: a q8_0 conversation memory with llama.cpp's Hadamard rotation (53 % of the f16 cache, 6 / 6 answers identical); the grammar mask 13× faster at the median; a code audit and full docs pass; [thesis.md](thesis.md). Left: 1-bit decode measured against llama-server, pinned and idle |
| **0.4.2** | **released** 2026-10-08 | with 0.4.1 (never tagged): logprobs on Ollama's API and `logprobs_sha256` on receipts; `max_tokens: 0` as llama-server; a request whose client has gone stops; GPU objects released on drop; ternary on the GPU bit-exact; CI on aarch64; the console and Savante in one theme with a dark-mode switch; Savante's calculator; `install.sh restart` |
| **0.5.2** | **released** 2026-12-20 | the card test shows its result under the button and measures it (time per case, the rate, that rate against one token); the card is found with no setting taking part; the test's energy measured on the test machine; the WebGPU reference |
| **0.5.1** | **released** 2026-12-20 | the 1-bit kernel as a WebGPU and a WebGL 2 shader, bit-exact on the card tried; the Space tests a visitor's card with it; browseML gives a card that passed a share of the rows (no gain claimed) and counts this device's part of every answer |
| **0.5.0** | **released** 2026-12-19 — the hardware milestone opens | the first card that is not the laptop's, an RTX 4090 through CUDA, with the 1-bit kernel bit-exact on every row; bankML's measurements checked from outside; power that is not measured says why; the Admin tab says what a change will do |
| **0.4.93** | **released** 2026-12-18 | with 0.4.92 (never tagged): the tokenizer 3–4× faster with the same ids; the console's Send button never covered; the Space reworked |
| **0.4.91** | **released** 2026-12-17 | a Power card: what each answer cost, reading and writing apart, against your usual; a missing reading says why; buttons go down when pressed |
| **0.4.9** | **released** 2026-12-16 | a container's or a systemd unit's memory cap counts when the second copy of the 1-bit weights, the prompt cache and an integrated card's share are decided |
| **0.4.8** | **released** 2026-12-16 | each answer says what the graphics card computed and which kernel ran; a mode that makes the card work, to measure it; the README on one page |
| **0.4.7** | **released** 2026-12-15 | the 1-bit kernel by table lookup: answers 2.2–2.5× faster than 0.4.6, prompts 1.7×, ggml's bits; a second copy of the 1-bit weights in memory |
| **0.4.6** | released with 0.4.7 | joules per prompt token and per answer token, energy on every receipt, [`testing/power_study.py`](../testing/power_study.py); the q8_0 quantizer on AVX2 |
| **0.4.5** | released with 0.4.7 | gitmind ingestion with embeddings: incremental publish (nothing re-embedded), .memory embedded, every vector naming its weights, memgit versions in PostgreSQL, recall from PostgreSQL at answer time, a browseML bundle ingested into an agent's .memory, sysdiag in SELF for machine questions |
| **0.4.4** | **released** 2026-10-15 | `.memory` versions: every add and remove a commit in a private repository of its own, restore any version from the tab, gitmind (vendored) keeping the ledger, no backup sources |
| **0.4.3** | **released** 2026-10-09 | browseML: bankML in the browser, verified, with a receipt, identical to llama-server on 9 / 9 answers (WebAssembly SIMD, threads, relaxed SIMD where exact); the console's first answer from a warm prefix; `.context`; Savante's machine panel; the Diagnostics desk; the Space's lean landing |

## Every release

Every release passed the full gate (build, tests, clippy, every suite, every oracle, the A/Bs and the decode budgets)
before it was tagged; its record is `testing/results/<version>.txt`, and the details are in
**[CHANGELOG.md](../CHANGELOG.md)**. The latest release is 0.5.2, in the hardware milestone that 0.5.0 opened; 0.4.0 was the milestone before. What comes next is
in the changelog's *Unreleased* sections until its gate passes and it is tagged.

| version | what it brought |
|---|---|
| [0.5.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.2) | **The card test shows and measures what it ran** — the result under the button with a table per case, the rate and that rate against one token of Bonsai-1.7B; detection with no setting taking part, the choices only after a usable card is found; the test's energy at the processor's counter on the test machine (2.6–4.0 W against 1.6–2.3 W idle, every row bit-exact); [webgpu.md](webgpu.md). Page files and documents only |
| [0.5.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.1) | **The graphics card in the browser** — the 1-bit kernel as a WebGPU shader and a WebGL 2 shader, bit-exact against the CPU kernel on 12,264 of 12,264 rows (Radeon Vega 3; WebGPU on SwiftShader too); the Space's Admin tests a visitor's own card with it; browseML gives a card that passed a share of each 1-bit matrix's rows, with identical answers and no gain claimed; each answer counts what this device computed; a browser's name is never shown as the card |
| [0.5.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.5.0) | **The hardware milestone opens** — the first card that is not the laptop's, an RTX 4090 through CUDA, with the 1-bit kernel bit-exact on every row; bankML's measurements checked from outside; power that is not measured says why; the Admin tab says what a change will do; the Engine tab and the power card show totals since the engine started. The Vulkan component has no NVIDIA row yet, and the CUDA backend is 0.5.x |
| [0.4.93](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.93) | **The tokenizer, 3–4× faster, the same ids** — 11.3 → 42.1 MB/s on Qwen3 and Bonsai's vocabulary, 3.0× on SmolLM2's, every id unchanged (the tokenizer oracles); with 0.4.92, Send is never covered in the console's field; the Hugging Face Space reworked (triad genesis, the field docked at the bottom); 71 of 71 gate stages |
| [0.4.91](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.91) | **A Power card** — the last answer's joules for reading and writing apart with their watts and joules per token, against the median of earlier answers, a bar for each of the last 32, tokens per Wh; `package_sensor`, `power_source` and `battery_percent` in `/bankml/usage`, so a missing reading says why; the console's warm-up no longer taken for the last answer; buttons that go down when pressed; 19 oracles with the graphics chip made to compute in two |
| [0.4.9](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.9) | **A container's memory cap counts** — the second copy of the 1-bit weights, the prompt cache's default size and an integrated card's share are decided by the room under the control group's cap (cgroup v2 and v1), not by the whole machine's free memory; checked under systemd caps beside 0.4.8 |
| [0.4.8](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.8) | **What the graphics card and the kernel really did** — `gpu_share`, `gpu_ms` and `kernel` on each answer's record; `BANKML_GPU_FORCE=on` and a third mode in the power study; the receipt says what the card is offered, not what it did; 17 / 17 llama.cpp b11192 oracles, two again with the card made to compute; the README on one page and a map of the docs |
| [0.4.7](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.7) | **The 1-bit kernel by table lookup** (with 0.4.5 and 0.4.6, never tagged) — answers 2.2–2.5× faster than 0.4.6 and prompts 1.7×, measured on one laptop; 17 / 17 llama.cpp b11192 oracles with it on; energy split into prompt and answer and carried by the receipt; the q8_0 quantizer on AVX2 (13×); prompts read with integer sums; `.history` and `.memory` published to PostgreSQL incrementally, every vector naming its weights |
| [0.4.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.4) | **`.memory` versions, with gitmind** — every add, remove and restore of `.memory` a commit in a private repository of its own (`<state>/memgit/`), never in an agent's own repository (the THOT rung's locator); restore any version from the `.memory` tab, forward only; gitmind 0.1.0 vendored in [`sAGI/gitmind/`](../sAGI/gitmind/), its ledger recording each change, with no backup sources; `BANKML_MEMORY_GIT=0` turns it off |
| [0.4.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.3) | **browseML: bankML in the browser** — the same engine compiled to WebAssembly (`wasm32-wasip1`, and `-threads` on Web Workers for cross-origin-isolated pages), the model verified as `serve` verifies and `serve`'s receipt on every answer, 9 / 9 answers identical to llama-server b11192's record; exact SIMD for the 1-bit kernel, the f16 paths and the tiled attention kernel, relaxed SIMD only where `relaxed_madd` is fused (2 threads: 2.76 tok/s writing); the kernels' tests under Node's WASI (`tools/browseml.sh test`); the console's first answer from a warm persona prefix; `.context`; Savante's machine panel and the switch both ways; the Diagnostics desk and Inspector; `.memory` per response window; the Space's lean landing |
| [0.4.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.2) | **Logprobs on Ollama's API and receipts over them** (with 0.4.1, never tagged) — `/api/chat` and `/api/generate` take `logprobs`/`top_logprobs` and carry llama-server b11192's entries (19 / 19); receipts carry `logprobs_sha256`; `max_tokens: 0` samples one token as llama-server does (7 / 7); a native run stops when its client goes away (6 / 6); every GPU object released on drop; the ternary kernel on the GPU bit-exact; CI natively on aarch64; one theme and a dark-mode switch for the console and Savante, a way back from Savante; Savante's exact calculator; `install.sh restart` |
| [0.4.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.0) | **Milestone: native serving complete** — everything Savante and mindX ask of llama-server, answered by bankML's own engine and identical to llama-server b11192; 1-bit decode at least at llama-server's speed (the pinned 8B A/B, 3 of 3 rounds, median 2.02 against 0.77 tokens/s under the same load, answers identical), so `auto` takes the 1-bit files too; a q8_0 KV cache with llama.cpp's Hadamard rotation (6 / 6); the grammar mask 13× faster; `cache_prompt: false` honoured; Q/K/V and gate/up in one pool wake; `GET /bankml/status` and serve's status page; the console's ultimate-input-field landing, Engine, Diagnostics (every sAGI component, traces) and Thesis tabs; `scientific.diagnostic` (32 / 32 tokens bit-equal to 18 decimals) |
| [0.3.8](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.8) | **The serving contract**: the context limit (a full context stops with `length`, a prompt that does not fit refused with llama-server's 400, 8 / 8), slots saved, erased and restored as llama-server's slot API (19 / 19, across a restart), a host prompt cache for conversations that take turns through one slot (14 / 14, `cache_n` identical), and logprobs, streamed and not (14 / 14, every logprob the same float) — all against llama-server b11192 |
| [0.3.7](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.7) | **The whole sampler chain; bankML measures itself; the GPU limiter; the bankML console**: typical-p, top-n-σ, XTC, dynamic temperature and DRY token-identical to llama-server (76 / 76 per model, 16 / 16 refusals; libstdc++'s `std::sort` ported, 876 / 876); TTFT on every receipt, llama-server's `timings`, `/bankml/metrics` (pp, tg, J/token) and power and GPU readings in `/bankml/usage`; `BANKML_GPU_LIMIT` (memory and duty cycle) and per-shape GPU calibration (the Vega 3's 18 % decode penalty removed); `./install.sh power` (opt-in RAPL); `bankml.persona` and [`sAGI/console.py`](../sAGI/console.py) — four tabs, a measured SELF block, D3 diagnostics, iNFT infotags |
| [0.3.6](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.6) | **The penalties** (O2): llama.cpp b11192's `llama_sampler_penalties` — repeat, frequency and presence penalties over `repeat_last_n`, first in the chain and again on a grammar's redraw, the window filled by the whole prompt as llama-server fills it; token-identical to llama-server on mindx-gen39, Bonsai-1.7B and Bonsai-8B (56 / 56 each, greedy and seeded, 12 / 12 refusals with its message), live through `/v1` and `/api/chat` (85 / 85); on `/v1`, `/api/*`, a Modelfile `PARAMETER` and the C API; a sampler refusal on `/v1` is a 400 |
| [0.3.5](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.5) | **JSON schemas and `bankml create`** (O6b, O5's first cut): llama.cpp b11192's `json_schema_to_grammar` and the chat parser's wrapping ported (`schema.rs`), per template (Qwen3 and ChatML), byte-identical on 173 schemas × 3 templates; answers under schemas token-identical to llama-server on all five native models (28 / 28, 11 / 11, 56 / 56 × 3), length cuts included; the content rule checked against llama.cpp's own parser on 30,063 texts per template (two fixes); `bankml convert` (safetensors → GGUF F16, the same bytes as b11192's converter, now also run directly) and `bankml create` / `/api/create` / `/api/delete` / `/api/copy` (Ollama's Modelfile, derived models as verified layers); promote.py's persona Modelfile for `mindx-gen39` token-identical end to end (27 / 27, two ways); `num_ctx` fitted as Ollama fits it; `/api/ps` names the derived model |
| [0.3.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.4) | **mindX's own model, natively** (O4, with O3's F16): the Llama graph (NORM RoPE, no Q/K norms), tied embeddings (Bonsai-1.7B, refused until now), F16 weights by ggml's two paths chosen by shape (`vec_dot_f16`, llamafile's tinyBLAS; 552,268 of 552,268 `mul_mat` elements bit-exact), SmolLM2's `smollm` pre-tokenizer and two ChatML templates, JSON mode's ChatML grammar; SmolLM2-135M-Instruct and `mindx-gen39` (mindXtrain39) converted by b11192's own converter from pinned safetensors and pinned; token-identical to llama-server on every oracle family (whole model, greedy short/long/deep, seeded, conversations, JSON mode, live `/v1` and `/api`, C API); `mindx-gen39` resolves Ollama's tag; F16 decode 38 vs 41 tok/s, attention faster for every model; fixed: `</s>` in the Qwen3 vocabulary is a special token, as llama-vocab makes it |
| [0.3.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.3) | **JSON mode, token-identical to llama-server** (O6's first cut): llama.cpp's GBNF grammar engine ported to Rust ([`bankML/grammar.rs`](../bankML/grammar.rs), zero crates), the grammar llama-server b11192 builds for `response_format: json_object` with its generation-prompt prefill, and `common_sampler_sample`'s check-then-masked-redraw, so seeded answers consume the generator as the server's do; `/v1` `response_format`/`json_schema`/`grammar`, Ollama `format: "json"`, `bankml_chat`, `bankml generate --json`; oracles: llama.cpp's own grammar sampler (196 of 196 runs, 1,645 whole-vocabulary masks) and llama-server's answers greedy and seeded on both 8B models; the end-of-generation set now llama.cpp's 6 tokens, not 2 |
| [0.3.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.2) | **a C API** (`capi/`, `libbankml.so`/`.a`, [`capi/include/bankml.h`](../capi/include/bankml.h), [docs/CAPI.md](CAPI.md)): `bankml_open` runs `serve`'s verification, `bankml_chat` gives `serve --native`'s answer and receipt (the same code), and `bankml_log` is a printf-style C-variadic function **defined in Rust** (byte-identical to libc `snprintf` on every supported conversion; the rest marked, never guessed); still zero external crates; **Rust 1.99**, pinned in `rust-toolchain.toml`, passing every bit-exact oracle |
| [0.3.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.1) | Ollama's API on `bankml serve --native`, **native only** (what the forward pass cannot do is refused with a reason, never proxied): `/api/chat` and `/api/generate` (NDJSON, Ollama's counts and durations, the receipt), `/api/tags` listing every pin with whether bankML plays it, `/api/ps`, `/api/show`; `--registry` names every pinned model, one resident at a time, each load verified, `keep_alive`; `/api/chat` identical to `/v1/chat/completions` and llama-server's record turn by turn; [docs/OLLAMA.md](OLLAMA.md), the gap matrix against what mindX asks of Ollama and the O1–O8 track; Savante's Interaction tab is only the conversation (settings on Admin) |
| [**0.3.0**](https://github.com/cryptoAGI/bankml/releases/tag/v0.3.0) | **milestone: Savante answered by bankML's own forward pass.** `bankml serve --native` gives llama-server's answers turn by turn (9 of 9 conversation turns identical: text, counts, prompt-cache reuse), about 8× faster on the ternary model; Savante's engine setting (`auto` uses it for the ternary files); the docs brought up to date |
| [0.2.14](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.14) | the GPU works inside the forward pass (a calibrated share of every 1-bit matrix's rows, beside the CPU threads) with every token oracle still exact; the Vega 3's driver does not fuse FMA, so bankml computes a correctly rounded FMA itself (Boldo–Melquiond); the on-card oracle now catches an unfused driver. Speed on this laptop: unchanged within noise (next: batched submissions) |
| [0.2.13](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.13) | the first GPU kernels (bankml's own SPIR-V, no shader compiler): Q1_0 matrix–vector bit-exact on the Radeon Vega 3, `bankml gpu --verify`; mindXtrain in Rust begins (author and score stages identical to mindXtrain: 84 of 84, 3,000 of 3,000); bankML branding and the DeltaVerse $ |
| [0.2.12](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.12) | batched prefill (same bits, a micro-batch per matrix–matrix product); [`bankML/gpu/`](../bankML/gpu/), the video-card component: every GPU found through Vulkan (no crates, loaded at run time) merged with the kernel's view, and the GPUs Hugging Face rents (`bankml gpu --remote`, listed never started); GPU kernels next, bit-exact before use |
| [0.2.11](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.11) | P3 step eleven: sampling — llama-server's sampler chain reproduced, same seed, same tokens on 40 of 40 continuations (temperatures 0–1.5, top-k 5–128, top-p, min-p); `bankml generate --sample` |
| [0.2.10](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.10) | P3 step ten: long contexts — ggml's split-KV decode kernel (14 of 14 rows at 3 and 4 threads; its reduction is FMA-contracted in the binary); llama-server's tokens on 3 of 3 continuations running to ~300 cells (600 tokens) |
| [0.2.9](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.9) | P3 step nine: long prompts — ggml's tiled flash attention and llama.cpp's micro-batching reproduced (150 of 150 rows; the reference kernel would match 1); llama-server's greedy tokens on 6 of 6 prompts of 111–116 tokens |
| [**0.2.8**](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.8) | **P3 step eight: the ternary model.** The same forward pass over Q2_0_g64; bit-exact against the shipped ggml (1,064 of 1,064 rows) and token-identical to llama-server running the ternary model (6 of 6 prompts); **2.3–2.4 tokens/s against llama-server's 0.30, about 8×, the first end-to-end lead** |
| [**0.2.7**](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.7) | **P3 step seven: the whole model.** Every layer, `output_norm` and the logits bit-exact against the shipped ggml (1,064 of 1,064 rows); greedy generation token-identical to llama-server b11192 on 6 of 6 chat prompts; `bankml generate` |
| [0.2.6](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.6) | P3 step six: the feed-forward block (SwiGLU with ggml's own vectorized expf); all of layer 0 bit-exact against the shipped ggml, 112 of 112 rows, and a 24,600-value SwiGLU sweep |
| [0.2.5](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.5) | P3 step five: layer 0's attention (f16 K/V cache, ggml's flash attention reference path, grouped-query), `wo` and the residual, bit-exact against the shipped ggml, 84 of 84 rows |
| [0.2.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.4) | P3 step four: layer 0's Q, K and V (projections, head norms, YaRN RoPE) bit-exact against the shipped ggml, 140 of 140 rows at positions to 63,214; matching needed ggml's compiled FMAs, read from the binary |
| [0.2.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.3) | P3 step three: the embedding lookup and the first RMS norm of bankml's own forward pass, bit-exact against the shipped ggml on 300 of 300 tokens |
| [0.2.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.2) | P3 step two: the chat template, byte-identical to llama.cpp on 317 of 317 conversations; the ternary headline re-measured with the model resident: 0.231 s per token, 9.45× |
| [0.2.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.1) | P3 step one: bankml's own tokenizer (no crates), token-identical to llama.cpp on 4,258 of 4,258 recorded cases, `bankml tokenize` |
| [**0.2.0**](https://github.com/cryptoAGI/bankml/releases/tag/v0.2.0) | **milestone**: every document checked against the code and records (23 corrections); the fourth audit fixed; bankml's ternary kernel prepared for llama.cpp (`upstream/`, bit-exact 200,000/200,000, 3.4× the shipped scalar path) |
| [0.1.9](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.9) | the system prompt's KV saved across restarts: first answer after a restart 132 s → 15 s, identical; history counted in the engine's own tokens and never silently dropped; the third audit fixed; bge-m3 live |
| [0.1.8](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.8) | speed on fixed resources: SHA-NI pin 5.5× (a server start 25 s → 7 s); a chat window that keeps the prompt cache warm (8 moves in 60 turns, not 48); CPU/RAM sliders with bankml's own psutil (`sys.rs`); n-gram speculation opt-in; `MIT OR Apache-2.0`; docs in `docs/` |
| [0.1.7](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.7) | the second audit (gateway, chat path, commitments, agents, PostgreSQL, chain) fixed and tested; receipts bound to the request; RFC 6962 Merkle tree; bge-m3 embedding ([embedding.md](embedding.md)); [research.md](research.md) and [oracles.md](oracles.md) |
| [0.1.6](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.6) | the first audit of 0.1.5 fixed, each finding with a test: carrier switch, downloads, view mode, pronunciation |
| [0.1.5](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.5) | the model importer (catalogue, Hugging Face, Ollama; open source only; sha256-pinned); readable metrics; the VOICE dock; Savante reads the thesis; Savante.opus |
| [0.1.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.4) | DreamKnobs in view mode; a timer that counts real seconds |
| [0.1.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.3) | Savante's own voice (open parts: Cori's body, Jaimla's pitch); PLAY that plays; a card with depth |
| 0.1.2 | Savante speaks: introduction and voice examples, pre-rendered |
| [0.1.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.1) | the aivatar card, a chosen aivatar, a layout that moves both ways |
| [0.1.0](https://github.com/cryptoAGI/bankml/releases/tag/v0.1.0) | **milestone**: the iNFT path (prepare, simulate, owner signs, load from a token) and the full gate |
| [0.0.9](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.9) | custom agents, THOT bundles, PostgreSQL connector |
| [0.0.8](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.8) | `.history` search, Responses, `.memory`, Metrics, Merkle proofs |
| [0.0.7](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.7) | the LAN view, response times, arrangeable layout, usage.md |
| [0.0.6](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.6) | `bankml serve`: answers behind the gate, with receipts; the Savante UI |
| [0.0.5](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.5) | three ternary kernel variants measured and rejected, with their numbers |
| [0.0.4](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.4) | where the time goes; a faster 1-bit prefill |
| [0.0.3](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.3) | the zero-dependency thread pool; the 8B 1-bit oracle; `testing/` |
| [0.0.2](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.2) | the first audit: guard hardened, `verify`, soundness fix |
| [0.0.1](https://github.com/cryptoAGI/bankml/releases/tag/v0.0.1) | the guard and pin; the `Q1_0` and `Q2_0_g64` kernels, bit-exact against llama.cpp b11192 |

## 0.3.0: bankML answers Savante itself

As written for that release.

Since 0.3.0, `bankml serve --native` answers Savante from **bankML's own forward pass**, with no llama-server
underneath. It is built from zero-dependency Rust, step by step since 0.2.1, and every step is proven against
llama.cpp b11192:
- **the same tokens:** the tokenizer, the chat template, every layer and all 151,669 logits bit-exact, and all
  three of ggml's CPU attention kernels. Greedy and seeded sampling give llama-server's tokens on every oracle case,
  and whole Savante-style conversations through llama-server's own chat endpoint are **identical turn by turn**:
  the text, the token counts and the prompt-cache reuse (9 of 9 turns);
- **faster where llama.cpp is weakest:** on the ternary model, 2.3–2.4 tokens/s against llama-server's 0.30, about
  8×, with the same tokens. On the 1-bit model llama-server was still faster at 0.3.0 (2.8 against 1.9–2.0), so
  Savante's default engine setting, `auto`, uses bankML for the ternary files and llama-server for the rest. After
  0.3.4's attention work one loaded-machine pair read 2.30–2.59 against 2.33–2.48; in 0.4.0 the pinned 8B A/B
  ([`testing/decode_ab.py`](../testing/decode_ab.py)) put bankML at or above llama-server in 3 of 3 rounds (median 2.02 against 0.77 tokens/s
  under the same load, answers identical), so `auto` now takes the 1-bit files too;
- **the video card, when there is one:** a GPU found through Vulkan works inside the forward pass after it proves on
  the card that it gives the CPU's bits (`bankml gpu --verify`), and changes no token;
- **verified, with receipts:** the same guard, sha256 pin and receipt as before, now naming the engine that did the
  arithmetic.

Limits at 0.3.0: the Qwen3 1-bit and ternary models; one conversation slot; top-k, top-p, min-p and temperature (the
samplers Savante uses), refusing the others rather than approximating them. Since then: the Llama architecture in F16
(0.3.4) and the penalties (0.3.6). Still one slot, requests answered one at a time, and top-k only from 1 to 128;
anything not reproduced is refused with the reason. The next release (0.3.7, not yet tagged) adds the rest of
llama-server's default sampler chain; see [CHANGELOG.md](../CHANGELOG.md).
