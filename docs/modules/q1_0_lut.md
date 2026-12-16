# `bankML/q1_0_lut.rs` — the 1-bit kernel by table lookup: 32 rows at a time, and ggml's bits

**Code:** [`bankML/q1_0_lut.rs`](../../bankML/q1_0_lut.rs)

## Summary

A lane of ggml's 1-bit dot product is four weights, each +1 or −1, times four quantized activation values. That sum has
only 16 possible values. This kernel computes the 16 once per activation and looks them up for 32 rows at once with
`pshufb`. It runs both the answer (`Weights::mv`, `mv_many`) and the prompt (`Weights::mm`) on AVX2 CPUs.

The rows have to lie side by side for this, so each 1-bit matrix is held a second time in memory, in another order
(`Packed`). Where memory is short, or without AVX2, the kernels of [q1_0.md](q1_0.md) and
[q1_0_panel.md](q1_0_panel.md) run. Either way the bits are ggml b11192's.

## Why the bits are the same

- The tables hold ggml's own integer sums, made with its wrapping i8 negation, so a −128 needs no other path.
- The float steps are those of [q1_0_panel.md](q1_0_panel.md): one per weight block where the four activation scales share
  a power of two and no step of ggml's four can round; ggml's four steps otherwise.
- ggml's eight lanes stay separate to the end and are added in its order, eight rows per vector.

## Technical usage

```rust
pub struct Packed { /* private */ }
impl Packed {
    pub fn new(pool: &Pool, w: &[u8], rows: usize, n: usize) -> Option<Self>  // None: no AVX2, or under 32 rows
    pub fn rows(&self) -> usize                                               // whole groups of 32
}
pub struct Part<'a> { pub w: &'a [u8], pub p: &'a Packed, pub from: usize, pub out: &'a mut [f32] }
pub fn mat_vec_parts_par(pool: &Pool, a: &Q8Act, parts: &mut [Part])
pub fn mat_mul_par(pool: &Pool, w: &[u8], p: &Packed, rows: usize, cols: &[Q8Act], out: &mut [f32])
```

`BANKML_PACK=on|off` decides whether the matrices are packed. Unset, they are when the memory available is at least 1.5
times their size plus 512 MiB. Since 0.4.9 a container's or a systemd unit's
memory cap counts too: the room left under it must be 1.5 times their size plus 128 MiB ([`cap_room`](sys.md)). Each matrix is packed at its first
product, so the first prompt after a load pays for it.

## Layout

- A packed weight block is 576 bytes for 32 rows, as in the file: 32 f16 scales, then per lane two vectors of sign nibbles
  (q8 blocks 0 and 1, then 2 and 3). The row order inside a vector is the one two `punpck` steps undo.
- The tables are 8 bytes per activation value: 32 KB at n = 4096, 96 KB at n = 12288. `Q8Act::tables` makes them once, so Q, K
  and V share them.
- Rows past the last whole group, and rows the GPU's share leaves at the front of a group, go through `vec_dot_act`.

## How it is verified

- `lut_bit_exact_with_ref`: 200 rounds against `q1_0::vec_dot_ref`, on quantized activations and arbitrary bytes (−128, zero,
  subnormal, infinite and negative scales, negative weight scales). Both float paths must have been taken.
- `packed_products_match_unpacked`: through the pool at 1 and 3 threads, several matrices, every kind of first row, and five
  columns.
- The llama.cpp oracles ([oracles.md](../oracles.md)): all 17 chosen passed with
  `BANKML_PACK=on` ([the record](../../testing/partial/0.4.7-oracles.txt)). 0.4.7's release gate passed too
  ([record](../../testing/results/0.4.7.txt)), with the kernel left to the default choice and not recorded.

## Efficiency

Whole answers on a Ryzen 3 3200U (Zen+), GPU off, 54 prompt tokens and 64 generated, medians, 2026-12-15
([the record](../../testing/partial/0.4.7-speed.txt)). "Rows" is 0.4.6's kernels, the same binary with `BANKML_PACK=off`:

| | answer, tokens/s, rows → packed | prompt, tokens/s | J per answer token |
|---|---:|---:|---:|
| Bonsai-8B, 1 thread (3 rounds) | 1.31 → 3.09 | 1.99 → 3.47 | 4.56 → 2.03 |
| Bonsai-8B, 4 threads (2 rounds) | 2.56 → 6.38 | 4.62 → 7.89 | 3.62 → 1.58 |
| Bonsai-1.7B, 1 thread (3 rounds) | 5.46 → 12.00 | 9.12 → 15.35 | 1.09 → 0.51 |

The joules are the processor's (RAPL), what it draws at rest included. The first answer after a load also pays for packing,
which a warm-up request left out of these figures. `bench_q1_0_lut` and `bench_q1_0_lut_prefill` time the kernel alone.

## Tried and taken out

For prompts, in 0.4.8, 64 columns on the same laptop:

- **Tiles:** a few columns' tables kept in the cache while several groups of rows go by. One thread gained 1–3 % on most shapes and
  15 % at best on one (4096 rows of 12288). Four threads gained nothing on the larger shapes and lost up to 4 %. The arithmetic is
  the limit here, not the cache.
- **Two or four columns a pass,** the weights split into nibbles once for all of them: 1.15 ns per 32 weights against 1.11 one column
  at a time, at the same clock. The split is a small part of the work.

## Limitations

- x86_64 with AVX2, FMA and F16C only.
- The 1-bit matrices take their size in memory once more, and the file's pages stay cached until the system needs the room.
- On Zen 3, measured only as a whole release against 0.4.4 ([the record](../../testing/partial/0.4.7-mindx-server.txt)), not kernel against kernel.

## See also

- [q1_0.md](q1_0.md), [q1_0_panel.md](q1_0_panel.md), [par.md](par.md), [forward.md](forward.md)
