# `bankML/metrics.rs` — bankML's own measurements of its answers

**Code:** [`bankML/metrics.rs`](../../bankML/metrics.rs)

## Summary

`metrics.rs` (0.3.7) keeps one record per completion, taken inside the engine (`Native::complete_with`, which
`Native::complete` wraps since 0.3.8, so streamed, non-streamed and logprobs answers are all counted), in a ring of the
last 256, and serves them at `GET /bankml/metrics`. The definitions are the conventional ones, so the numbers compare with
llama.cpp's: time to first token (TTFT), prompt processing in tokens per second (llama-bench's `pp`), generation in tokens
per second (`tg`), and — when the CPU package's RAPL counter is readable — the energy a completion took and joules per
generated token. Nothing is estimated: a field that was not measured is `null`. The console's charts and the bankML
persona's SELF block read from here.

## Technical usage

```rust
pub const KEEP: usize = 256;
pub struct Record { pub at: f64, pub model: String, pub prompt_tokens: usize, pub cached_tokens: usize,
                    pub completion_tokens: usize, pub prompt_ms: f64, pub ttft_ms: Option<f64>, pub eval_ms: f64,
                    pub finish: String, pub grammar_ms: f64, pub resampled: usize, pub energy_j: Option<f64> }
impl Record { pub fn prompt_tps(&self) -> Option<f64>; pub fn eval_tps(&self) -> Option<f64>;
              pub fn joules_per_token(&self) -> Option<f64>; pub fn json(&self) -> String }
pub fn push(r: Record); pub fn records() -> Vec<Record>; pub fn json() -> String
```

- `model` is the GGUF's file stem; `at` the end of the completion in Unix seconds.
- `prompt_tps` counts only the prompt tokens actually computed, over `prompt_ms`. `cached_tokens` is the prefix found
  in the slot, or brought back from the host prompt cache ([prompt_cache.md](prompt_cache.md)); it is the `cache_n`
  of the answer's `timings`.
- `energy_j` is the difference of two `sys::energy_uj()` readings around the completion (the counter's wrap handled); it
  includes everything the package drew in that time, an integrated GPU too.
- Since 0.4.6 the energy also comes in its parts: `prompt_j` and `eval_j` (split where the prompt has been read), and `core_j`, the CPU
  cores' share of the package. `json` adds `joules_per_prompt_token` and `joules_per_eval_token`. `joules_per_token` still
  charges the prompt to the answer. Each is `null` when the counter cannot be read.
- Since 0.4.8 a record says who computed it. `kernel` is `lookup` or `rows` for a 1-bit model. `gpu_share` is the part of the
  generation's weight products a card computed (0 to 1), `gpu_ms` the time the card had work in hand, which includes any wait for the
  CPU to finish its own rows and so is an upper bound. Both are `null` when no card works.
  `gpu_prompt_share` is the same part for the prompt: 0 where the card's kernel takes one token at a time (Vulkan: the
  CPU reads prompts), a measured part on WebGPU, whose kernel reads a micro-batch's tokens in one dispatch. Every path
  that hands rows to a card is counted: one matrix, a group (Q/K/V, gate/up), and a micro-batch.
- `Record::json` adds the derived `prompt_tps`, `eval_tps` and `joules_per_token` to the stored fields.
- Since the release after 0.4.93: `Totals` (`metrics::totals()`) sums every completion since the engine started, which the
  ring of 256 cannot; `/bankml/metrics` carries it as `since_start` (`completions`, `prompt_tokens`,
  `computed_prompt_tokens`, `cached_tokens`, `completion_tokens`, `energy_j`, `measured`, `joules_per_token`), and the kept
  totals gain `computed_prompt_tokens` and `cached_tokens`. `prompt_tokens` is what was sent; only the computed part cost
  anything. Checked from outside by `testing/measure_check.py`.
- `GET /bankml/metrics` → `{"source", "kept", "keep", "prompt_tokens", "completion_tokens", "energy_j",
  "joules_per_token", "records": […]}`. The token totals cover every kept record; `energy_j` and `joules_per_token`
  only the records whose energy was measured (`null` when none was).

```sh
curl -s 127.0.0.1:18093/bankml/metrics | python3 -m json.tool | head
```

### The power card

Since 0.4.91 bankml serve's own page, and the console's Engine and Admin tabs, draw these fields as one Power card
([`bankML/status.js`](../../bankML/status.js), `powerOf` and `powerRows`):

- the processor chip's watts now; the whole computer's watts when it runs on its battery; what feeds it;
- the last answer's joules, and for reading and writing apart: joules, average watts (`prompt_j` / `prompt_ms`, `eval_j` / `eval_ms`) and
  joules per token;
- writing energy per token against the median of the earlier answers of the same model, once there are three; tokens written per Wh;
- a bar for each of the last 32 answers, reading below and writing above, and the sum over every answer kept.
- after 0.4.93, "since the engine started": `since_start`'s energy, how many requests were measured, and joules per
  token written; the Answers card counts requests since the start and parts the tokens read into computed and cached.

A one-token request that stops at its limit is the console warming the engine: it counts in the sum, never as the last answer.

When the chip's counter cannot be read the card says why, and how to allow it. In the console's Ask tab the line under an answer
carries its joules.

## How it is verified

Unit tests: `rates_and_energy_are_measured_or_null` (the rates, J/token, and `null` when not measured) and
`the_ring_keeps_the_last_ones`. Live (0.3.7, Bonsai-1.7B): a non-streamed answer's receipt carries `ttft_ms` (it was
`null` before), and the record matches the answer's `timings`. The card's arithmetic and words:
[`testing/test_power_card.mjs`](../../testing/test_power_card.mjs).

## Advantages and efficiency

- **Measured where the work is done.** The engine times its own prompt computation, first piece and generation, so the
  numbers do not include HTTP or the client.
- **Bounded and cheap.** A fixed ring of 256 records behind one mutex, one RAPL read before and after a completion.
- **Honest by construction.** `Option` fields render `null`; no field is ever derived from a guess.

## Limitations

- Energy needs `./install.sh power` (the counter is root-only by default) and covers the whole CPU package, not bankML
  alone; a discrete GPU's power is not included (no driver-neutral sensor).
- The same `energy_j` is on the answer's receipt since 0.4.6, so tokens, time and energy of one answer stay together.
- The ring is in memory: a restart empties it (the console keeps its own log of exchanges).

## See also

[sys.md](sys.md) · [native.md](native.md) · [serve.md](serve.md) · [prompt_cache.md](prompt_cache.md) · [console.md](console.md) · [../usage.md](../usage.md) §13
