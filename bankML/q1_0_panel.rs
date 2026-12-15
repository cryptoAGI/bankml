// SPDX-License-Identifier: MIT OR Apache-2.0
//! Q1_0 on AVX2 with one float step per 128 weights instead of four, and the same bits ([module doc](../docs/modules/q1_0_panel.md)).
//!
//! ggml sums a weight block as `d1₀·s₀ ⊕ d1₁·s₁ ⊕ d1₂·s₂ ⊕ d1₃·s₃` (f32, per lane), then `acc = fma(d0, sum, acc)`.
//! Each `d1` is an f16, an integer `m` of 11 bits times a power of two. With the four on one power `2^e`, the sum is
//! `2^e · Σ mₖ·sₖ`; while `Σ mₖ·max|sₖ| ≤ 2^24` every partial sum is an integer an f32 holds exactly, so no step of
//! ggml's rounds and integer arithmetic gives its value. The test is made once per activation block, when the panel
//! is built. A block that fails it (or holds a −128, which ggml's i8 negation wraps) takes ggml's own float steps, with
//! the sign expansion shared by the columns as in `q1_0::vec_dot_act_1x4_sel_avx2`.
#![cfg(target_arch = "x86_64")]

use crate::q1_0::{Q8Act, Q1_0_BYTES, QK1_0, QK8_0};
use std::arch::x86_64::*;

/// Weight blocks per pass over a panel: the panel part of one pass stays in a 32 KB L1.
const SEG: usize = 16;
/// Rows whose accumulators are kept between passes.
const ROWS: usize = 32;

/// `pshufb` controls: q8 block k's 32 lanes take sign bytes 4k..4k+4, eight lanes each.
const SH: [[i8; 32]; 4] = {
    let mut s = [[0i8; 32]; 4];
    let mut j = 0;
    while j < 128 {
        s[j / 32][j % 32] = (j / 8) as i8;
        j += 1;
    }
    s
};

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// `C` prepared activations side by side. Per weight block: the quants (4 q8 blocks × C × 32 bytes), `T` = Σ mₖ·Σq per
/// lane (C × 32), `2·mₖ` as i16 pairs (4 × C × 4), `2^e` (C × 4).
pub struct Panel<const C: usize> {
    lines: Vec<Line>,
    /// per weight block: 0 when every column is on the integer path, else 1 + its place in `steps`
    float: Vec<u32>,
    steps: Vec<Steps<C>>,
}

/// What the float path reads for one weight block: the f32 scales and Σq per lane, `[k][column]`.
struct Steps<const C: usize> {
    d: [[f32; C]; 4],
    tot: [[[i32; 8]; C]; 4],
    /// a column holds −128: negate as ggml does
    wraps: bool,
}

const fn t_at(c: usize) -> usize {
    128 * c
}
const fn m_at(c: usize) -> usize {
    160 * c
}
const fn e_at(c: usize) -> usize {
    176 * c
}
const fn stride(c: usize) -> usize {
    (180 * c).next_multiple_of(64)
}

/// The four scales on one power of two: `(mₖ, 2^e)`, or `None` when one is negative, not finite or wider than 14 bits.
fn common_scale(d: &[f32]) -> Option<([i32; 4], f32)> {
    let parts: [(i32, i32); 4] = std::array::from_fn(|k| {
        let b = d[k].to_bits();
        let (exp, man) = ((b >> 23 & 0xff) as i32, (b & 0x7f_ffff) as i32);
        match (d[k] == 0.0, b >> 31 == 0 && exp > 0 && exp < 255) {
            (true, _) => (0, i32::MAX),
            (_, false) => (-1, 0),
            _ => {
                let m = man | 0x80_0000;
                let z = m.trailing_zeros() as i32;
                (m >> z, exp - 150 + z)
            }
        }
    });
    let e = parts.iter().map(|p| p.1).min()?;
    if parts.iter().any(|p| p.0 < 0) {
        return None;
    }
    if e == i32::MAX {
        return Some(([0; 4], 1.0)); // four zero scales
    }
    let mut m = [0i32; 4];
    for (o, (man, ek)) in m.iter_mut().zip(parts) {
        if man != 0 {
            let s = ek - e;
            if s > 14 || (man as i64) << s > 16383 {
                return None;
            }
            *o = man << s;
        }
    }
    Some((m, 2f32.powi(e)))
}

impl<const C: usize> Panel<C> {
    pub fn new(cols: [&Q8Act; C]) -> Self {
        const { assert!(C >= 1) };
        assert!(cols.iter().all(|a| a.n() == cols[0].n()));
        let nb = cols[0].n() / QK1_0;
        let st = stride(C);
        let mut lines = vec![Line([0; 64]); nb * st / 64];
        let (mut float, mut steps) = (vec![0u32; nb], Vec::new());
        // SAFETY: Line is 64 plain bytes
        let bytes = unsafe { std::slice::from_raw_parts_mut(lines.as_mut_ptr() as *mut u8, nb * st) };
        for (i, b) in bytes.chunks_exact_mut(st).enumerate() {
            let mut f = Steps { d: [[0.0; C]; 4], tot: [[[0; 8]; C]; 4], wraps: false };
            let mut off = false;
            for (c, a) in cols.iter().enumerate() {
                let ds = &a.d()[i * 4..i * 4 + 4];
                let qs = &a.qs()[i * QK1_0..(i + 1) * QK1_0];
                let mut mag = [0i32; 4];
                let mut wraps = false;
                for k in 0..4 {
                    f.d[k][c] = ds[k];
                    let q = &qs[k * QK8_0..(k + 1) * QK8_0];
                    for (o, &v) in b[(k * C + c) * 32..].iter_mut().zip(q) {
                        *o = v as u8;
                    }
                    for (l, g) in q.as_chunks::<4>().0.iter().enumerate() {
                        f.tot[k][c][l] = g.iter().map(|&v| v as i32).sum();
                        mag[k] = mag[k].max(g.iter().map(|&v| (v as i32).abs()).sum());
                        wraps |= g.contains(&i8::MIN);
                    }
                }
                f.wraps |= wraps;
                let fits = common_scale(ds).filter(|(m, _)| !wraps && (0..4).map(|k| m[k] as i64 * mag[k] as i64).sum::<i64>() <= 1 << 24);
                let Some((m, p)) = fits else {
                    off = true;
                    continue;
                };
                for l in 0..8 {
                    let t: i32 = (0..4).map(|k| m[k] * f.tot[k][c][l]).sum();
                    b[t_at(C) + c * 32 + l * 4..][..4].copy_from_slice(&t.to_le_bytes());
                }
                for k in 0..4 {
                    let two = (2 * m[k]) as u32;
                    b[m_at(C) + (k * C + c) * 4..][..4].copy_from_slice(&(two << 16 | two).to_le_bytes());
                }
                b[e_at(C) + c * 4..][..4].copy_from_slice(&p.to_le_bytes());
            }
            if off {
                steps.push(f);
                float[i] = steps.len() as u32;
            }
        }
        Panel { lines, float, steps }
    }

    /// Weight blocks on the float path, of `n / 128` (for the records).
    pub fn float_blocks(&self) -> usize {
        self.steps.len()
    }

    /// `put(r, values)` for every row of `rs`: row r of `w` · the C columns, each with the bits of `vec_dot`.
    ///
    /// # Safety
    /// AVX2, FMA and F16C are present and `w` holds the rows of `rs` (`n / 128` blocks each).
    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows(&self, w: &[u8], rs: std::ops::Range<usize>, mut put: impl FnMut(usize, [f32; C])) {
        let nb = self.float.len();
        let rb = nb * Q1_0_BYTES;
        let mut r0 = rs.start;
        while r0 < rs.end {
            let g = (rs.end - r0).min(ROWS);
            let mut acc = [[_mm256_setzero_ps(); C]; ROWS];
            let mut b0 = 0;
            while b0 < nb {
                let b1 = if nb - b0 < SEG + SEG / 2 { nb } else { b0 + SEG };
                for (r, acc) in acc[..g].iter_mut().enumerate() {
                    self.pass(w.as_ptr().add((r0 + r) * rb), b0, b1, acc);
                }
                b0 = b1;
            }
            for (r, acc) in acc[..g].iter().enumerate() {
                put(r0 + r, std::array::from_fn(|c| hsum(acc[c])));
            }
            r0 += g;
        }
    }

    /// Blocks `b0..b1` of one row, added to its accumulators.
    #[inline]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn pass(&self, row: *const u8, b0: usize, b1: usize, acc: &mut [__m256; C]) {
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let one = _mm256_set1_epi8(1);
        let mut p = (self.lines.as_ptr() as *const u8).add(b0 * stride(C));
        for i in b0..b1 {
            let xb = row.add(i * Q1_0_BYTES);
            let d0 = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128((xb as *const u16).read_unaligned() as i32)));
            let signs = _mm256_broadcastsi128_si256(_mm_loadu_si128(xb.add(2) as *const __m128i));
            let f = *self.float.get_unchecked(i);
            if f != 0 {
                self.float_block(p, &self.steps[f as usize - 1], signs, d0, acc);
                p = p.add(stride(C));
                continue;
            }
            let mut v = [_mm256_setzero_si256(); C];
            for (k, sh) in SH.iter().enumerate() {
                let sh = _mm256_loadu_si256(sh.as_ptr() as *const __m256i);
                let u = _mm256_min_epu8(_mm256_and_si256(_mm256_shuffle_epi8(signs, sh), bit), one);
                for (c, v) in v.iter_mut().enumerate() {
                    let q = _mm256_load_si256(p.add((k * C + c) * 32) as *const __m256i);
                    let m = _mm256_set1_epi32((p.add(m_at(C) + (k * C + c) * 4) as *const i32).read());
                    let s = _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), m);
                    *v = if k == 0 { s } else { _mm256_add_epi32(*v, s) };
                }
            }
            for (c, (v, acc)) in v.iter().zip(acc.iter_mut()).enumerate() {
                let x = _mm256_cvtepi32_ps(_mm256_sub_epi32(*v, _mm256_load_si256(p.add(t_at(C) + c * 32) as *const __m256i)));
                let e = _mm256_broadcast_ss(&*(p.add(e_at(C) + c * 4) as *const f32));
                *acc = _mm256_fmadd_ps(_mm256_mul_ps(x, e), d0, *acc);
            }
            p = p.add(stride(C));
        }
    }

    /// ggml's own float steps for one weight block. `2·Σ₊q − Σq` is ggml's `Σ ±q` unless a quant is −128.
    #[inline(never)]
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn float_block(&self, p: *const u8, f: &Steps<C>, signs: __m256i, d0: __m256, acc: &mut [__m256; C]) {
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let (one, two) = (_mm256_set1_epi8(1), _mm256_set1_epi16(2));
        let mut ab = [_mm256_setzero_ps(); C];
        for (k, sh) in SH.iter().enumerate() {
            let x = _mm256_and_si256(_mm256_shuffle_epi8(signs, _mm256_loadu_si256(sh.as_ptr() as *const __m256i)), bit);
            let u = _mm256_min_epu8(x, one);
            for (c, ab) in ab.iter_mut().enumerate() {
                let q = _mm256_load_si256(p.add((k * C + c) * 32) as *const __m256i);
                let s = if f.wraps {
                    let neg = _mm256_cmpeq_epi8(x, _mm256_setzero_si256());
                    let sy = _mm256_sub_epi8(_mm256_xor_si256(q, neg), neg);
                    _mm256_madd_epi16(_mm256_maddubs_epi16(one, sy), _mm256_set1_epi16(1))
                } else {
                    let pos2 = _mm256_madd_epi16(_mm256_maddubs_epi16(u, q), two);
                    _mm256_sub_epi32(pos2, _mm256_loadu_si256(f.tot[k][c].as_ptr() as *const __m256i))
                };
                let (s, d1) = (_mm256_cvtepi32_ps(s), _mm256_broadcast_ss(&f.d[k][c]));
                *ab = if k == 0 { _mm256_mul_ps(d1, s) } else { _mm256_fmadd_ps(d1, s, *ab) };
            }
        }
        for (acc, ab) in acc.iter_mut().zip(ab) {
            *acc = _mm256_fmadd_ps(d0, ab, *acc);
        }
    }
}

/// ggml's horizontal sum.
#[inline]
#[target_feature(enable = "avx2")]
fn hsum(v: __m256) -> f32 {
    let mut r = _mm_add_ps(_mm256_extractf128_ps(v, 1), _mm256_castps256_ps128(v));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    _mm_cvtss_f32(_mm_add_ss(r, _mm_movehdup_ps(r)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_0::{has_avx2, quantize_row_q8_0, tests::Rng, vec_dot_ref, Q8_0_BYTES};

    fn weights(r: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut w = vec![0u8; blocks * Q1_0_BYTES];
        w.iter_mut().for_each(|b| *b = r.next() as u8);
        for b in w.as_chunks_mut::<Q1_0_BYTES>().0 {
            b[..2].copy_from_slice(&crate::q1_0::f32_to_f16((r.f() * 0.05).abs() + 1e-5).to_le_bytes());
        }
        w
    }

    fn check<const C: usize>(r: &mut Rng, kind: u64) -> (usize, usize) {
        let (rows, nb) = (1 + (r.next() % 70) as usize, 1 + (r.next() % 100) as usize);
        let w = weights(r, rows * nb);
        let ys: Vec<Vec<u8>> = (0..C).map(|_| {
            let mut y = vec![0u8; nb * 4 * Q8_0_BYTES];
            match kind {
                // what the engine makes: quantized activations, outliers included
                0 => quantize_row_q8_0(&(0..nb * 128).map(|_| r.act()).collect::<Vec<_>>(), &mut y),
                // every quant and every scale, −128, zero, subnormal, infinite and negative scales included
                _ => {
                    y.iter_mut().for_each(|b| *b = r.next() as u8);
                    for b in y.as_chunks_mut::<Q8_0_BYTES>().0 {
                        let h = match r.next() % 6 { 0 => 0, 1 => (r.next() % 1024) as u16, 2 => 0x7c00, _ => 0x2000 + (r.next() % 0x900) as u16 };
                        b[..2].copy_from_slice(&(h | if r.next().is_multiple_of(16) { 0x8000 } else { 0 }).to_le_bytes());
                        if r.next().is_multiple_of(2) {
                            b[2..].iter_mut().for_each(|q| if *q == 128 { *q = 127 });
                        }
                    }
                }
            }
            y
        }).collect();
        let acts: Vec<Q8Act> = ys.iter().map(|y| Q8Act::from_q8_0(nb * 128, y)).collect();
        let p = Panel::<C>::new(std::array::from_fn(|c| &acts[c]));
        let mut seen = 0;
        unsafe {
            p.rows(&w, 0..rows, |i, v| {
                seen += 1;
                for c in 0..C {
                    let want = vec_dot_ref(nb * 128, &w[i * nb * Q1_0_BYTES..], &ys[c]);
                    assert!(v[c].to_bits() == want.to_bits() || v[c].is_nan() && want.is_nan(), "C {C} kind {kind} row {i} col {c}: {} for {want}", v[c]);
                }
            })
        };
        assert_eq!(seen, rows);
        (p.float_blocks(), nb)
    }

    /// Every row and column has the bits of the scalar model of ggml, on both paths.
    #[test]
    fn panel_bit_exact_with_ref() {
        if !has_avx2() {
            return;
        }
        let mut r = Rng(20261215);
        let mut n = [(0, 0); 2];
        for round in 0..240 {
            let kind = round % 2;
            for (f, b) in [check::<1>(&mut r, kind), check::<4>(&mut r, kind), check::<6>(&mut r, kind), check::<8>(&mut r, kind)] {
                n[kind as usize].0 += f;
                n[kind as usize].1 += b;
            }
        }
        // both paths were taken in both kinds
        assert!(n.iter().all(|(f, b)| *f > 0 && f < b), "{n:?}");
    }

    /// The bound is tight where it matters: the largest sum an f32 still holds exactly is taken, one above is not.
    #[test]
    fn the_exactness_bound() {
        assert_eq!(common_scale(&[0.5, 1.0, 2.0, 0.0]), Some(([1, 2, 4, 0], 0.5)));
        assert_eq!(common_scale(&[0.0; 4]), Some(([0; 4], 1.0)));
        assert_eq!(common_scale(&[1.0, f32::INFINITY, 1.0, 1.0]), None);
        assert_eq!(common_scale(&[1.0, -1.0, 1.0, 1.0]), None);
        assert_eq!(common_scale(&[1.0, 32768.0, 1.0, 1.0]), None);
    }

    /// Activations as the 8B makes them: its blocks off the integer path are 0.16 % at n = 4096 and 8 % at n = 12288
    /// (42 prompt and 24 answer tokens). `Rng::act` puts half of them there, which no layer does.
    ///
    /// `cargo test --release -- --ignored bench_q1_0_panel --nocapture --test-threads=1`
    #[test]
    #[ignore = "benchmark; run with --release --nocapture"]
    fn bench_q1_0_panel() {
        use std::{hint::black_box, time::Instant};
        let mut r = Rng(77);
        for (n, rows, wide) in [(4096usize, 1024usize, 2u64), (12288, 512, 80)] {
            let w = weights(&mut r, rows * n / 128);
            let acts: Vec<Q8Act> = (0..24).map(|_| {
                let mut x: Vec<f32> = (0..n).map(|_| r.f() * r.f() * 4.0).collect();
                for b in x.as_chunks_mut::<128>().0 {
                    if r.next() % 1000 < wide {
                        b[(r.next() % 128) as usize] = 150.0;
                    }
                }
                Q8Act::quantize(&x)
            }).collect();
            let per = |cols: usize| (rows * cols * n / 32) as f64;
            let mut o = vec![0f32; rows * 24];
            let mut t = vec![vec![]; 6];
            for _ in 0..9 {
                let t0 = Instant::now();
                for c in (0..24).step_by(4) {
                    for i in 0..rows {
                        black_box(unsafe { crate::q1_0::vec_dot_act_1x4_sel_avx2(&w[i * n / 128 * Q1_0_BYTES..], std::array::from_fn(|k| &acts[c + k])) });
                    }
                }
                t[0].push(t0.elapsed().as_nanos() as f64 / per(24));
                fn go<const C: usize>(w: &[u8], rows: usize, acts: &[Q8Act], o: &mut [f32]) -> f64 {
                    let t0 = Instant::now();
                    for (g, a) in acts.as_chunks::<C>().0.iter().enumerate() {
                        let p = Panel::<C>::new(std::array::from_fn(|c| &a[c]));
                        unsafe { p.rows(w, 0..rows, |i, v| v.iter().enumerate().for_each(|(c, v)| o[(g * C + c) * rows + i] = *v)) };
                    }
                    black_box(o);
                    t0.elapsed().as_nanos() as f64
                }
                t[1].push(go::<4>(&w, rows, &acts, &mut o) / per(24));
                t[2].push(go::<6>(&w, rows, &acts, &mut o) / per(24));
                t[3].push(go::<8>(&w, rows, &acts, &mut o) / per(24));
                let t0 = Instant::now();
                for a in &acts[..4] {
                    for i in 0..rows {
                        black_box(unsafe { crate::q1_0::vec_dot_act_sel_avx2(&w[i * n / 128 * Q1_0_BYTES..], a) });
                    }
                }
                t[4].push(t0.elapsed().as_nanos() as f64 / per(4));
                t[5].push(go::<1>(&w, rows, &acts[..4], &mut o) / per(4));
            }
            for (name, mut v) in ["1x4 (0.4.5)", "panel x4", "panel x6", "panel x8", "decode (0.4.5)", "panel x1"].iter().zip(t) {
                v.sort_by(f64::total_cmp);
                eprintln!("n {n:>5}  {name:<15} {:.3} / {:.3} ns per 32 weights·column (min / median)", v[0], v[4]);
            }
        }
    }
}
