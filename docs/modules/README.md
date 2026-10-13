# bankML's source, module by module

One page per module of `bankML/` (and the C API in `capi/`). Each says what the module does and who calls it
(**Summary**), its public interface with real signatures (**Technical usage**), the oracles and tests that prove it
(**How it is verified**), why it is useful and how it keeps processing efficient (**Advantages and efficiency**), and
what it refuses or does not do yet (**Limitations**), then links (**See also**). Where a module has history or
rationale worth keeping, it is under **Design notes**. Each page marks what a
version added ([../releases.md](../releases.md)). All the documents: [../index.md](../index.md).

The code's own comments stay short and definitive — each file's header ends with `Details: docs/modules/<name>.md`
— and these pages are where the explanation lives (the 2026-10-06 audit moved the narrative here). The build history —
how each phase was reached, with its evidence — is in [../BUILD_HISTORY.md](../BUILD_HISTORY.md).

## The path of a request

```
 client ──► serve.rs (OpenAI /v1)  ─┐
        └─► ollama.rs (Ollama /api) ─┼─► native.rs (registry, residency, the slot) ─► forward.rs (the graph, KV cache)
 C API ──► capi (libbankml) ────────┘        │  gate: bankml.rs verify = gguf.rs guard + sha256.rs pin   │
                                             │  text: tokenizer.rs, chat.rs                              ▼
                                             │  draw: sampler.rs, grammar.rs, schema.rs      q1_0 · q2_0 · f16 · gpu
                                             │  keep: prompt_cache.rs (slot states in RAM)     (par.rs threads)
                                             └─ measure: metrics.rs per answer; sys.rs usage
```

## Pages

| page | module | in one line |
|---|---|---|
| **The gate** | | |
| [bankml.md](bankml.md) | [`bankml.rs`](../../bankML/bankml.rs) | the crate root: `verify` (guard, then pin), `Verified`, the ggml types, the log sink |
| [gguf.md](gguf.md) | [`gguf.rs`](../../bankML/gguf.rs) | the GGUF header parser, the guard (`play \| refuse \| need_more`), `Mmap` |
| [sha256.md](sha256.md) | [`sha256.rs`](../../bankML/sha256.rs) | FIPS 180-4 sha256 with SHA-NI, the `FORK.json` pin |
| **The arithmetic** | | |
| [q1_0.md](q1_0.md) | [`q1_0.rs`](../../bankML/q1_0.rs) | ggml's 1-bit format and its product, bit-exact, AVX2 |
| [q1_0_panel.md](q1_0_panel.md) | [`q1_0_panel.rs`](../../bankML/q1_0_panel.rs) | the 1-bit prefill kernel: integer sums where they are exact, ggml's bits |
| [q1_0_lut.md](q1_0_lut.md) | [`q1_0_lut.rs`](../../bankML/q1_0_lut.rs) | the 1-bit kernel by table lookup over packed rows, for answers and prompts: ggml's bits |
| [q2_0.md](q2_0.md) | [`q2_0.rs`](../../bankML/q2_0.rs) | ggml's ternary format, and the kernel llama.cpp lacks on x86 (~9–10×) |
| [f16.md](f16.md) | [`f16.rs`](../../bankML/f16.rs) | ggml's two F16 products, chosen by shape as ggml chooses them |
| [par.md](par.md) | [`par.rs`](../../bankML/par.rs) | the zero-dependency thread pool; bits independent of thread count |
| [gpu.md](gpu.md) | [`gpu/`](../../bankML/gpu/) | Vulkan through dlopen, bankML's own SPIR-V, a verified card's share of the rows |
| [host.md](host.md) | [`host.rs`](../../bankML/host.rs) | where the engine runs: server hosts (the binary, the C API) and client hosts (browseML in the visitor's browser) |
| [sys.md](sys.md) | [`sys.rs`](../../bankML/sys.rs) | machine facts and the process's usage (`bankml usage`, `/bankml/usage`): CPU, memory, GPU busy and memory, package power |
| [metrics.md](metrics.md) | [`metrics.rs`](../../bankML/metrics.rs) | bankML's own measurements of its answers: TTFT, pp and tg tokens/s, energy per token (`/bankml/metrics`) |
| **The model** | | |
| [forward.md](forward.md) | [`forward.rs`](../../bankML/forward.rs) | the Qwen3 and Llama graphs, the KV cache (f16, or q8_0 with llama.cpp's rotation, 0.4.0), ggml's three attention kernels |
| [tokenizer.md](tokenizer.md) | [`tokenizer.rs`](../../bankML/tokenizer.rs), [`unicode_letters.rs`](../../bankML/unicode_letters.rs) | llama.cpp's tokenizer and pre-tokenizers |
| [chat.md](chat.md) | [`chat.rs`](../../bankML/chat.rs) | the chat templates, byte-identical, chosen by the template's sha |
| **The answer** | | |
| [sampler.md](sampler.md) | [`sampler.rs`](../../bankML/sampler.rs) | llama-server's whole default sampler chain (0.3.7), same seed same tokens |
| [grammar.md](grammar.md) | [`grammar.rs`](../../bankML/grammar.rs) | llama.cpp's GBNF engine, JSON mode and the content rule; the vocabulary trie (0.4.0) |
| [schema.md](schema.md) | [`schema.rs`](../../bankML/schema.rs) | `json_schema_to_grammar` and the chat wrapping, per template |
| **Serving** | | |
| [native.md](native.md) | [`native.rs`](../../bankML/native.rs) | the engine: the slot and prompt cache, the registry, one resident model |
| [prompt_cache.md](prompt_cache.md) | [`prompt_cache.rs`](../../bankML/prompt_cache.rs) | llama-server's host prompt cache: interleaved conversations each find their prefix again (0.3.8) |
| [serve.md](serve.md) | [`serve.rs`](../../bankML/serve.rs) | the gateway: OpenAI's API, receipts, the loopback rules |
| [ollama.md](ollama.md) | [`ollama.rs`](../../bankML/ollama.rs) | Ollama's API, natively |
| [create.md](create.md) | [`create.rs`](../../bankML/create.rs) | `bankml create`: Modelfiles as verified layers over pinned models |
| [convert.md](convert.md) | [`convert.rs`](../../bankML/convert.rs) | `bankml convert`: safetensors → GGUF, byte-identical to llama.cpp's converter |
| [main.md](main.md) | [`main.rs`](../../bankML/main.rs) | the `bankml` command line |
| [capi.md](capi.md) | [`capi/`](../../capi/) | `libbankml` and the printf-style log; the full reference is [../CAPI.md](../CAPI.md) |
| **Training** | | |
| [train.md](train.md) | [`train/`](../../bankML/train/) | mindXtrain's author and score stages, identical to its Python |
| **The console** | | |
| [console.md](console.md) | [`sAGI/console.py`](../../sAGI/console.py) | bankML as itself: five tabs (Ask, Admin, Receipts, Logs, Diagnostics), the measured SELF block, traces |
| [selfsearch.md](selfsearch.md) | [`sAGI/selfsearch.py`](../../sAGI/selfsearch.py) | RAGE over bankML itself: code, docs, personas (mindx.persona), logs, .memory, .history, gitmind ledgers — BM25 + bge-m3, RRF |
| **Savante** | | |
| [calc.md](calc.md) | [`sAGI/calc.py`](../../sAGI/calc.py) | the calculator: exact arithmetic, in a panel and inside every question |

Install and configure: [../install.md](../install.md). Use: [../usage.md](../usage.md). The checks:
[../oracles.md](../oracles.md). Speed: [../PERFORMANCE.md](../PERFORMANCE.md).
