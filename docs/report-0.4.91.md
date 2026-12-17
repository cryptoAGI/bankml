# bankML 0.4.91: summary, report and the road to 0.5.0

Written 2026-12-17, after [v0.4.91](https://github.com/cryptoAGI/bankml/releases/tag/v0.4.91) was released. Every figure here links to its
record. The plan it ends with is a proposal: [TODO.md](TODO.md) stays the roadmap of record.

## In one paragraph

bankML 0.4.91 runs 1-bit, ternary and F16 language models with the same bits as llama.cpp b11192, and now says what each answer
cost in energy. Its release gate passed all 71 stages. Since 0.4.6, the 0.4 line has made 1-bit answers 2.2–2.5× faster (0.4.7)
and measured what a token costs in joules (0.4.6, 0.4.9's power study). Each answer now records whether the graphics chip helped
(0.4.8), and decisions respect a container's memory cap (0.4.9). It stays narrow: two model families, three weight formats, one
conversation at a time. Its speed was measured on one laptop and one server core, and its GPU proven on one integrated chip.

## What 0.4.91 brought

- **A Power card** on `bankml serve`'s page and in the console. It shows the processor chip's watts now and the last answer's joules,
  split into reading the prompt and writing the answer, with watts and joules per token for each. The energy per token is compared
  with the median of earlier answers on the same model. The card also shows tokens per Wh and a bar for each of the last 32 answers
  ([what it shows](modules/metrics.md#the-power-card)).
- **A missing reading says why.** `/bankml/usage` adds `package_sensor` (`ok`, `locked` or `none`), `power_source` and
  `battery_percent` ([sys.md](modules/sys.md)).
- **Fixed:** the console's one-token warm-up, sent after each answer, was shown as the last answer. It now counts only in the total.
- **Buttons go down when pressed**, in the console, Savante and its view page.

## How it was checked

| check | result | record |
|---|---|---|
| release gate | all 71 stages passed (116 unit tests, 8 command-line tests, clippy, every suite, every oracle, the A/Bs and decode budgets) | [0.4.91.txt](../testing/results/0.4.91.txt) |
| the 1-bit oracles with the lookup kernel on | 17 of 17 identical to llama.cpp b11192, and 2 more with the GPU forced to compute | [0.4.91-oracles.txt](../testing/partial/0.4.91-oracles.txt) |
| the GPU | bit-exact against the CPU on every 1-bit and ternary shape; all its memory released afterwards | [0.4.91-gpu.txt](../testing/partial/0.4.91-gpu.txt) |
| the Power card | 13 checks of its arithmetic and words ([test_power_card.mjs](../testing/test_power_card.mjs)); in a browser with Bonsai-1.7B, the GPU doing 13.6 % of the writing | [0.4.91-ui.txt](../testing/partial/0.4.91-ui.txt) |
| CI | build, tests and clippy on x86-64 and aarch64; the docs site | GitHub Actions on `3aba253` |

## What the 0.4 line measured

All on the test laptop (AMD Ryzen 3 3200U, 4 threads, 5.8 GB, Vega 3 integrated graphics) unless stated.

| what | figure | record |
|---|---|---|
| Bonsai-8B answers, 1 thread | 1.31 → 3.09 tokens/s (0.4.7's lookup kernel) | [0.4.7-speed.txt](../testing/partial/0.4.7-speed.txt) |
| Bonsai-8B answers, 4 threads | 2.56 → 6.38 tokens/s | same |
| Bonsai-8B on mindX's server (one Zen 3 core) | reads 3.4 → 8.3, writes 2.5 → 6.9 tokens/s | [0.4.7-mindx-server.txt](../testing/partial/0.4.7-mindx-server.txt) |
| energy, Bonsai-8B, 1 thread, plugged in | 1.66 J per token written at 4.11 tokens/s; 1.46 J per token read | [0.4.9-power-study.txt](../testing/partial/0.4.9-power-study.txt) |
| the GPU made to help (17.6 % of the writing) | 1 % faster, 17 % more energy per token; left to choose, bankML gives it 0.1 % | [PERFORMANCE.md](PERFORMANCE.md#energy-and-the-graphics-chip-049) |
| under a 1,000 MB memory cap | 0.4.8 was killed; 0.4.9 answers, at 0.5 tokens/s | [0.4.9-memory-cap.txt](../testing/partial/0.4.9-memory-cap.txt) |

## Limitations

**Of 0.4.91 itself**
- **The CPU cores' share of the power is not shown on AMD.** Linux reads only the first core's counter, so the card shows the whole
  chip's watts only.
- **The whole computer's watts are measured only on battery.** Plugged in, the card shows the processor chip alone.
- **Energy is a measurement of this machine, not of the model.** The same answer costs different joules on a warmer or busier
  laptop. 0.4.6's 4.54 J per token and 0.4.9's 1.66 J differ partly for that reason.
- **The console's Send button could be covered** in some layouts of the input field, and off the screen below about 1,000 px. Enter
  always sent. This is fixed in 0.4.92, which is not yet released (below).
- **On a phone turned on its side,** the console's header puts the Ask tab over the bankML name. Not fixed.
- **Where it runs:** the mindX server and the Hugging Face Space run 0.4.9. Neither has the Power card.

**Of bankML as it stands**
- **Narrow coverage.** Two architectures (Qwen3 and Llama) and three weight formats (`Q1_0`, `Q2_0_g64` and F16). Everything else,
  Llama 3.x included, is refused with the reason.
- **One reference build.** The bits match llama.cpp b11192's x86 AVX2 build. Other builds and instruction sets need their own oracles.
- **Measured on two machines.** Speed comes from one laptop and one server core. Nothing has been measured on ARM, AVX-512 or a
  discrete GPU.
- **One GPU.** Only the integrated Vega 3 has passed `bankml gpu --verify`. There, helping costs more energy than it saves. The
  ternary GPU kernel is bit-exact but not used for answers, and there is no F16 GPU kernel.
- **Reading a prompt is barely faster than writing** on mindX's server core, so a 900-token prompt waits minutes before the first word.
- **Serving limits.** One conversation at a time (as llama-server's `-np 1`), no continuous batching, and unsigned receipts.
- **llama.cpp still at install.** The native engine is the default, but `install.sh` still fetches llama-server b11192.
- **The lookup kernel costs memory:** a second copy of the 1-bit weights, about 1.1 GB for the 8B. The gate's
  `decode_budget_q1_0` still times the earlier kernel, so the lookup kernel's proof is the separate oracle run.

## Review of the roadmap

[TODO.md](TODO.md) sets the road to 1.0: 0.5.0 hardware, 0.6.0 more models, 0.7.0 mindXtrain in Rust, 0.8.0 trust, 0.9.0 the
release candidate. Reviewed against what has shipped:

- **Out of date.** TODO.md's opening still called 0.4.0 the latest release and the current plan. [status.md](status.md)'s table of
  the six 1.0 conditions said "where it stands at 0.4.2". Both now point here.
- **Done but still open.** The 0.4.0 milestone gate is unchecked in TODO.md, though 0.4.0 was gated and released (its record is
  [0.4.0.txt](../testing/results/0.4.0.txt)).
- **Not on the roadmap.** Energy per token (0.4.6, 0.4.9, 0.4.91), the lookup kernel (0.4.7) and the memory cap (0.4.9) shipped
  without TODO items. Energy belongs on the roadmap now, because it decides the GPU question below.
- **Still open from 0.4.x, "speed for the one brain"** (mindX's server): a profile of the 8B on one Zen 3 core, faster prefill,
  slot restore in production, short questions not waiting for long ones, the q8_0 KV cache's speed, n-gram speculation, a second
  thread, and a `znver3` build. None is started. The profile comes first: the others are ordered by guess until it exists.
- **The 1.0 conditions at 0.4.91:** llama.cpp only as the oracle, *partly* (the installer still fetches it); every
  architecture × format with its oracles, *met for what is supported*; at least the reference's speed everywhere, *partly* (1-bit and
  ternary ahead, F16 about 0.9×, two machines); stable interfaces, *not yet*; signed receipts, *not yet*; Savante and mindX on bankML
  by default, *largely* (mindX's server since 0.3.6).

## The approach to 0.5.0 (hardware)

**First, finish 0.4.92.** Its Send fix passed 19 of 19 oracles, clippy and the tests
([0.4.92-oracles.txt](https://github.com/cryptoAGI/bankml/blob/r0492/testing/partial/0.4.92-oracles.txt)), on branch `r0492`. Its release gate stopped at 15 of 71 stages, all
passing, because another program filled the laptop's memory. The gate needs about 1.5 GB more free disk and the memory back
before it runs again.

**Then 0.5.0, in an order that each step can be proven on hardware we have, before any step that needs hardware we would have to
rent.** Each step ends in an oracle or a paired measurement, as every step so far.

| step | what | proven by | needs |
|---|---|---|---|
| 1 | **Profile the 8B on one Zen 3 core** (carried over from 0.4.x): where a read token and a written token spend their time | a recorded profile at 64, 900 and 3,000 tokens | mindX's server, at a quiet hour |
| 2 | **Faster prefill on one core**, from what the profile shows | the gate's oracles, and a paired before and after on the server | step 1 |
| 3 | **The F16 GPU kernel**, bit-exact | `bankml gpu --verify` and an oracle on the Vega 3 | the laptop |
| 4 | **Batched GPU submissions** (Q/K/V and gate/up in one submission, one wait each) | a paired measurement of speed *and* joules per token on the Vega 3; kept only if it gains | the laptop |
| 5 | **The ternary GPU kernel used for answers**, eight lanes per row like the 1-bit one | the ternary oracles with the GPU forced; kept only if it beats the CPU | the laptop |
| 6 | **NEON kernels for ARM**, bit-exact against llama.cpp b11192's ARM build | kernel oracles in CI on GitHub's aarch64 runner, which already builds and tests bankML | CI |
| 7 | **CI on x86 without AVX2**, forced | the unit tests and kernel oracles on the fallback paths | CI |
| 8 | **AVX-512 and VNNI kernels**, bit-exact | kernel oracles on a Zen 4 or Intel machine | a machine with AVX-512; CI runners often have it |
| 9 | **The vendor matrix:** AMD discrete, NVIDIA (a rented T4 or L4 through Hugging Face) and Intel | `bankml gpu --verify` bit-exact on each card, then speed and joules | **your go-ahead and budget** for rented cards |
| 10 | **Several cards**, each with a share of every matrix's rows, the answer bit-identical to one card's | the oracles on a multi-card machine | **your go-ahead and budget** (a Hugging Face Job) |

**Why this order.** Steps 1–2 make answers faster where bankML actually serves people: mindX's server has no GPU, and a long prompt
there costs minutes. Steps 3–5 can be finished on the laptop, and the power study already showed that on this chip GPU help must
be measured in joules as well as tokens per second. Steps 6–8 use CI's own machines. Only steps 9–10 cost money, so they wait for
your decision.

**What 0.5.0 means when done:** every kernel bankML runs on x86 (AVX2 and AVX-512), ARM (NEON) and at least two GPU vendors is
bit-exact against llama.cpp b11192 on that hardware, with speed and energy recorded for each, and the release gate passes.
