# What is proven, what is limited, what comes next

**In one paragraph.** bankML is a Rust runtime for 1-bit, ternary and F16 language models, in one crate with no
dependencies. It computes exactly what llama.cpp b11192's compiled code computes, bit for bit, and it measures speed
only after that is proven. Other Rust inference engines exist, among them llama-rs/`llm`, candle, mistral.rs and
OxiLLaMa. What bankML adds is the standard it holds itself to: the same bits as the reference, checked by oracles in
the gate, through the whole model and the server, not only the tokenizer. With those bits fixed, it found that the
reference has no vectorised x86 kernel for ternary weights, and it closed that gap without changing a single answer.

**What is proven** (each claim re-run by the gate, records in [testing/results](../testing/results)):
- **Kernels:** every weight of Bonsai-1.7B and Bonsai-8B (1-bit) and Ternary-Bonsai-8B is bit-exact. The ternary
  matrix work runs 9.4–10.0× faster than llama.cpp's.
- **The whole model:** every row of every layer and all 151,669 logits are bit-exact. Greedy and seeded answers are
  the reference's tokens.
- **Serving:** conversations, the prompt cache, JSON mode, grammars, schemas, the whole sampler chain and logprobs
  all match llama-server, turn by turn and float by float. This holds through the OpenAI API, Ollama's API and the
  C API.
- **The GPU:** bankML writes its own shader code (SPIR-V, no SDK). A card does work only after `bankml gpu --verify`
  shows on that card that it gives the CPU's bits.

**Does the code conclude the thesis?** Not yet, and the thesis says when it will: at 1.0, when its six conditions
hold ([TODO.md](TODO.md#the-road-from-030-to-100)).

| 1.0 condition | where it stands at 0.4.91 ([report](report-0.4.91.md)) |
|---|---|
| llama.cpp only as the oracle, never at run time | **partly.** The native engine is the default for 1-bit and ternary files, but [`install.sh`](../install.sh) still fetches llama-server b11192 |
| every architecture × format has its oracles and passes them | **met for what is supported:** Qwen3 and Llama × Q1_0, Q2_0_g64 and F16 |
| at least the reference's speed on every format, on named machines | **partly.** Ternary is well ahead and 1-bit is level or ahead. F16 decode is about 0.93×, and everything was measured on one laptop and one server core |
| stable interfaces under semver | **not yet** (0.x) |
| signed receipts and a verifier anyone can run | **not yet.** Receipts are unsigned |
| Savante and mindX run on bankML by default | **largely.** It has been mindX's default engine on its VPS since 0.3.6 |

**Limitations, stated:**
- **Narrow coverage.** Two architectures (Qwen3, Llama) and three weight types (`Q1_0`, `Q2_0_g64`, F16).
  Everything else is refused with the reason. Llama 3.x is refused too, because its rope factors and pre-tokenizer
  are not done.
- **One reference build.** Bit-exactness is against b11192's haswell build on x86 with AVX2. Other builds and
  instruction sets need their own oracles.
- **Measured on one machine.** Speed figures come from one laptop (Ryzen 3 3200U, 5.8 GB). Since 2026-12-18 the oracles
  also pass on one Zen 3 server core (62 of 66 run there; [record](../testing/partial/0.4.98-vps.txt)), with its speed in
  [PERFORMANCE.md](PERFORMANCE.md). On that laptop the
  whole-token ternary gain falls to 2.1–3.6× when the 2.3 GB model does not stay cached.
- **The 1-bit decode lead was measured on a loaded machine.** The pinned A/B gave a median of 2.63× over 3 of 3
  rounds, but the laptop was busy at the time; an idle re-run is still owed.
- **One GPU.** The GPU is proven only on an integrated AMD Vega 3, and the ternary GPU kernel is not yet used for
  inference.
- **Serving limits.** One conversation slot (as `-np 1`), no continuous batching, unsigned receipts.

**Next steps** (from [TODO.md](TODO.md)):
1. **0.4.x:**
   - ~~the ternary kernel on the GPU~~: measured in 0.4.97, bit-exact but 4× slower than the CPU on the Vega 3, so
     it waits for a card with its own memory ([v5.md](v5.md));
   - re-measure 1-bit decode on an idle machine.
2. **0.5.0, hardware:**
   - the F16 GPU kernel (0.4.94, 0.4.96) and batched GPU submissions (0.4.98): done on the branch, not yet released;
   - a vendor matrix (AMD discrete, NVIDIA, Intel), each card proven by `--verify`;
   - AVX-512/VNNI kernels, NEON for ARM, and CI on x86 without AVX2.
3. **0.6.0, more models:**
   - Qwen3.8, the ternary line beyond Bonsai-8B, then IBM Granite and GLM on GPU;
   - Llama 3.x.
4. **0.7.0–0.9.0:**
   - mindXtrain in Rust, end to end;
   - signed receipts and a public verifier;
   - an installer that no longer fetches llama-server;
   - the release candidate.
5. **1.0.0:** all six conditions above met, each with its record.

## Phase by phase

| phase | what | state |
|---|---|---|
| P1 | GGUF guard (the three low-bit traps) + sha256 pin | **done** — Rust guard == Python guard, JSON for JSON; `bankml verify` = guard + pin as one gate (0.0.2) |
| P2 | `Q1_0` kernel (1-bit) | **done** — bit-exact on 1.72 B + 8.19 B weights (1.7B and 8B); decode at parity (1.02×), prefill 1.23× (0.2.2 gate); by table lookup, answers 2.2–2.5× 0.4.6's (0.4.7) |
| P2 | `Q2_0_g64` kernel (ternary) | **done** — bit-exact on 8.19 B weights; 9.4–10.0× decode per matrix, 12.9× prefill; one whole token 9.46× on three threads (0.2.2 gate) |
| P3 | Qwen3 forward pass (tokenizer, template, YaRN RoPE, GQA, f16 KV cache, flash attention, SwiGLU, sampling) | **done (0.2.1–0.2.11)**: token-identical to llama.cpp for the 1-bit and ternary models, including seeded sampling and every CPU attention kernel; the whole model bit-exact (1,064 of 1,064 rows each); about 8× llama-server on the ternary model |
| O4 | the Llama architecture, F16 weights, tied embeddings, SmolLM2's tokenizer and templates | **done (0.3.4)**: SmolLM2-135M-Instruct, mindX's own `mindx-gen39` and Bonsai-1.7B token-identical to llama-server b11192 (whole model 800 / 800 / 840 rows bit-exact; greedy, seeded, conversations, JSON mode, `/v1`, `/api`, C API); F16 at about 0.9× llama-server's speed |
| P0 | serve answers now through the reference, behind guard + pin + receipts | **done (0.0.6)**: `bankml serve`, receipt with the answer's sha256; Savante UI (view / interact) |
| P4 | OpenAI-compatible endpoint; bankML's own engine behind it; mindX provider | **0.3.0: `bankml serve --native`**, Savante answered by bankML's own forward pass, conversations identical to llama-server's (9 of 9 turns); **0.3.1: Ollama's API** (`/api/chat`, `/api/generate`, `/api/tags`, `/api/ps`, `/api/show`), a registry of pinned models with one resident and `keep_alive`, native only ([OLLAMA.md](OLLAMA.md)); **0.3.2: a C API** (`libbankml`, [CAPI.md](CAPI.md)) giving `serve --native`'s answers and receipts to an embedding program; **0.3.3: JSON mode** (`format: "json"`, `response_format: json_object`, GBNF `grammar`), token-identical to llama-server; **0.3.4: mindX's own lineage model** (`mindx-gen39`, asked for by its Ollama tag) answered natively; **0.3.5: JSON schemas** (any schema, llama-server's grammar on the model's template, answers token-identical) **and `bankml create`/`convert`** (mindXtrain's merged output plus promote.py's persona layer, token-identical end to end); **0.3.6: the penalties** (repeat, frequency and presence over `repeat_last_n`, the prompt in the window, token-identical to llama-server); mindX's default engine on its VPS since 2026-10-04. **0.3.7: llama-server's whole default sampler chain and self-measurement; 0.3.8: the context limit, slot save/restore, the host prompt cache and logprobs.** **0.4.0: a q8_0 KV cache and a faster grammar mask.** Later versions: [releases.md](releases.md) |
| UI | Savante: interact (chat, `.prompt`, `.history`, `.memory`, Responses, Metrics, RAGE search, custom agents, THOT, PostgreSQL) · view (LAN, read-only) · proof of data by commitments | **0.0.6–0.0.9**; aivatar card, her own voice, DreamKnobs 0.1.1–0.1.5 |
| models | import without friction: Bonsai-8B on first run; a pinned open-source catalogue, any Hugging Face GGUF, Ollama; open-source licences only; carrier switch with rollback | **0.1.5**, hardened 0.1.6 |
| memory | bge-m3 embeddings (the model mindX uses): meaning search fused with BM25, pgvector publishing | **0.1.7** ([embedding.md](embedding.md)) |
| audits | two full audits, every finding fixed with a test; RFC 6962 commitments; a hardened gateway | **0.1.6, 0.1.7** |
| code audit | every source file's comments made short and exact, the narrative moved to its [module page](modules/README.md); four bugs fixed, two GPU findings recorded | **2026-10-06** (0.4.0) |
| KV and grammar | a q8_0 KV cache with llama.cpp's Hadamard rotation; the grammar mask through a trie | **0.4.0**: 6 / 6 answers, 13× median mask |
| iNFT | mint an agent from its THOT bundle (prepared, simulated, signed by the owner), load one from a token | **0.1.0** — full path tested on a local devnet; the contract is not on a public chain yet |
| P5 | ARM / NEON, handheld | planned |

Since 0.0.6 bankml answers through the reference engine (P0), behind its gate and with a receipt. Since 0.2.7 it also
has its own forward pass (`bankml generate`), token-identical to llama.cpp on its oracle; since 0.2.8 for the
ternary model too, **end to end at 2.3–2.4 tokens/s against llama-server's 0.30 on the same laptop, with the same
tokens**; and since **0.3.0 it serves Savante with it** (`bankml serve --native`). The kernel budget explains the lead: the ternary matrix work for one token takes
**0.233 s** against llama.cpp's **2.204 s** on three threads, a matmul-bound ceiling of about **4.3 tokens/s**
against **0.45** (0.2.2 gate, model resident). Five more bit-exact kernel variants were measured in 0.0.4–0.0.5, and
none was reliably faster. On the test laptop bankml's ternary token runs about twice the memory floor (0.124 s), and
the 1-bit kernel is at the core's instruction limit (TECHNICAL §IV.5).
