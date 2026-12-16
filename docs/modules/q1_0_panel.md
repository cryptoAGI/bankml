# `bankML/q1_0_panel.rs` — the 1-bit prefill kernel: one float step per 128 weights, and ggml's bits

**Code:** [`bankML/q1_0_panel.rs`](../../bankML/q1_0_panel.rs)

## Summary

For each block of 128 weights, ggml b11192 takes four float steps, one per q8_0 block of the activation. This kernel
takes one, and its result has the same bits. It runs the prompt (`q1_0::mat_mul_act`, `mat_mul_act_par`) on AVX2 CPUs.
Decode keeps `q1_0::mat_vec`, because one column gains nothing here.

## Why the bits are the same

ggml computes, per lane, `sum = d1₀·s₀ ⊕ d1₁·s₁ ⊕ d1₂·s₂ ⊕ d1₃·s₃` in f32, then `acc = fma(d0, sum, acc)`.

- `s` is an integer, and each scale `d1` was an f16: an integer of at most 11 bits times a power of two.
- Bring the four scales to one power, `d1ₖ = mₖ·2^e`. The sum is then `2^e · Σ mₖ·sₖ`.
- While `Σ mₖ·max|sₖ| ≤ 2²⁴`, every partial sum is an integer that an f32 holds exactly. None of ggml's steps rounds, so
  integer arithmetic gives the same value.

`Panel::new` tests this once per activation block. If any column of a block fails it (scales too far apart, a scale that
is negative or not finite, a quant of −128), that block takes ggml's own float steps, with the sign expansion shared by
the columns.

## Technical usage

```rust
pub struct Panel<const C: usize> { /* private */ }
impl<const C: usize> Panel<C> {
    pub fn new(cols: [&Q8Act; C]) -> Self
    pub fn float_blocks(&self) -> usize
    pub unsafe fn rows(&self, w: &[u8], rs: Range<usize>, put: impl FnMut(usize, [f32; C]))
}
```

A panel lays `C` prepared activations side by side, in the order the kernel reads them. `rows` walks 32 rows over 16
weight blocks at a time, so the part of the panel in use stays in a 32 KB L1. `mat_mul_act_par` builds each panel once,
on whichever worker reaches it first, and every worker reads it.

## How often a block leaves the integer path

Counted on real activations (42 prompt and 24 answer tokens, 2026-12-15):

| model | matrix input | blocks on the float path, per column |
|---|---|---|
| Bonsai-8B | n = 4096 | 0.16 % |
| Bonsai-8B | n = 12288 (`ffn_down`) | 8.05 % |
| Bonsai-1.7B | n = 2048 | 0.05 % |
| Bonsai-1.7B | n = 6144 (`ffn_down`) | 15.76 % |

All of them are scales too far apart; none reached the 2²⁴ bound or held a −128. A panel takes the float path when any
of its columns does, so its rate is higher than the column's.

## How it is verified

- `panel_bit_exact_with_ref`: 240 rounds at C = 1, 4, 6 and 8 against `q1_0::vec_dot_ref`, on quantized activations and
  on arbitrary bytes (−128, zero, subnormal, infinite and negative scales). Both paths must have been taken.
- `the_exactness_bound`: which scales share a power and which are refused.
- `q1_0::tests::par_bit_exact_with_single_thread`: `mat_mul_act_par` at 1–4 threads.
- The forward-pass and llama-server oracles ([oracles.md](../oracles.md)) run through it: all 17 chosen passed
  ([the record](../../testing/partial/0.4.5-q1_0-panel.txt)).

## Efficiency

`bench_q1_0_panel`, Ryzen 3 3200U (Zen+), one thread, 2026-12-15, ns per 32 weights·column, the fastest of nine passes, in
three runs on a machine with other load:

| | the 1×4 tile it replaces | panel of four | less time |
|---|---:|---:|---:|
| n = 4096, 0.2 % of columns' blocks on the float path | 2.57–2.90 | 2.11–2.44 | 16–20 % |
| n = 12288, 8 % | 2.77–3.09 | 2.32–2.72 | 12–16 % |

Panels of six and eight columns measured about the same as four. One column (decode) measured at parity, so decode keeps its
kernel. These are kernel times: the whole prompt has not been timed before and after.

A benchmark has to use the model's own rate of float blocks. `Rng::act`, the outlier-heavy test data, puts half of all
blocks on the float path, and there a first version of this kernel measured slower than the one it replaces.

## Limitations

- x86_64 with AVX2, FMA and F16C only; elsewhere `vec_dot_act` runs, with the same bits.
- Not yet measured on Zen 3, the CPU of mindX's production node.

## See also

- [q1_0.md](q1_0.md), [par.md](par.md), [../PERFORMANCE.md](../PERFORMANCE.md), [../TODO.md](../TODO.md)
