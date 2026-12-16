// SPDX-License-Identifier: MIT OR Apache-2.0
//! Q1_0 by table lookup on AVX2: 32 rows at a time, ggml's bits ([module doc](../docs/modules/q1_0_lut.md)).
//!
//! ggml keeps eight f32 lanes; a lane of one q8 block is four weights, so `Σ ±q` there is one of 16 values. They are
//! computed once per activation and looked up with `pshufb` for 32 rows at once, which needs the rows' sign nibbles
//! side by side ([`Packed`]). The float steps are ggml's: one per weight block where the four scales share a power of
//! two and no step of its four can round (`q1_0::common_scale`), else its four. The tables are made with ggml's
//! wrapping i8 negation, so a −128 needs no other path.
//!
//! [`Packed::new`] answers `None` where the CPU has no AVX2, FMA and F16C; the row kernels of `q1_0` run there.
#![cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]

#[cfg(target_arch = "x86_64")]
use crate::q1_0::QK8_0;
use crate::par::Pool;
use crate::q1_0::{vec_dot_act, Q8Act, Q1_0_BYTES, QK1_0};
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Rows per group: one ymm of sign bytes.
pub const ROWS: usize = 32;
/// One weight block of a group: 32 f16 scales, then per lane two vectors of nibble pairs (q8 blocks 0|1<<4, 2|3<<4).
const BLOCK: usize = ROWS * Q1_0_BYTES;
/// One weight block of the tables: per lane, per q8 block, 16 low bytes then 16 high bytes.
const TABLE: usize = 8 * 4 * 32;

#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Line([u8; 64]);

/// The sign byte that holds row `r` of a group: the place the two `punpck` steps of the kernel bring back in row order.
const fn place(r: usize) -> usize {
    let (v, e) = (r / 8, r % 8);
    if e < 4 { 4 * v + e } else { 16 + 4 * v + e - 4 }
}

/// Whole groups of 32 rows of a Q1_0 matrix, the same bytes in another order. Rows past the last group are not held.
pub struct Packed {
    lines: Vec<Line>,
    groups: usize,
    nb: usize,
}

/// AVX2, FMA and F16C.
fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    return crate::q1_0::has_avx2();
    #[cfg(not(target_arch = "x86_64"))]
    false
}

impl Packed {
    /// `w`'s whole groups in the kernel's order, made on the pool; `None` without the CPU features or with under 32 rows.
    pub fn new(pool: &Pool, w: &[u8], rows: usize, n: usize) -> Option<Self> {
        assert_eq!(n % QK1_0, 0);
        let nb = n / QK1_0;
        let (rb, groups) = (nb * Q1_0_BYTES, rows / ROWS);
        assert!(w.len() >= rows * rb);
        if !available() || groups == 0 || nb == 0 {
            return None;
        }
        let mut lines = vec![Line([0; 64]); groups * nb * BLOCK / 64];
        let (next, base) = (AtomicUsize::new(0), lines.as_mut_ptr() as usize);
        pool.run(&|_| loop {
            let g = next.fetch_add(1, Ordering::Relaxed);
            if g >= groups {
                break;
            }
            for i in 0..nb {
                // SAFETY: block i of group g, inside `lines`; each group is claimed by one worker
                let b = unsafe { &mut *((base as *mut u8).add((g * nb + i) * BLOCK) as *mut [u8; BLOCK]) };
                for r in 0..ROWS {
                    let x = w[(g * ROWS + r) * rb + i * Q1_0_BYTES..].first_chunk::<Q1_0_BYTES>().unwrap();
                    b[2 * r..2 * r + 2].copy_from_slice(&x[..2]);
                    let at = place(r);
                    for h in 0..4 {
                        // byte h of the four q8 blocks: lanes 2h (low nibbles) and 2h + 1 (high nibbles)
                        let (b0, b1, b2, b3) = (x[2 + h], x[6 + h], x[10 + h], x[14 + h]);
                        b[64 + 128 * h + at] = b0 & 15 | b1 << 4;
                        b[96 + 128 * h + at] = b2 & 15 | b3 << 4;
                        b[128 + 128 * h + at] = b0 >> 4 | b1 & 0xf0;
                        b[160 + 128 * h + at] = b2 >> 4 | b3 & 0xf0;
                    }
                }
            }
        });
        Some(Packed { lines, groups, nb })
    }

    /// Rows held: a multiple of 32.
    pub fn rows(&self) -> usize {
        self.groups * ROWS
    }
}

/// How one weight block of an activation is summed.
#[derive(Clone, Copy)]
struct Step {
    /// the integer multipliers, as i16 pairs (q8 blocks 0,1 and 2,3); unused on the float path
    m: [i32; 2],
    /// their power of two; 0 marks the float path
    e: f32,
    d: [f32; 4],
}

/// One activation as tables.
pub struct Tables {
    lines: Vec<Line>,
    steps: Vec<Step>,
}

impl Tables {
    pub fn new(a: &Q8Act) -> Self {
        assert!(available());
        let nb = a.n() / QK1_0;
        let mut lines = vec![Line([0; 64]); nb * TABLE / 64];
        let mut steps = Vec::with_capacity(nb);
        for (i, t) in lines.as_chunks_mut::<{ TABLE / 64 }>().0.iter_mut().enumerate() {
            let q = a.qs()[i * QK1_0..].first_chunk::<QK1_0>().unwrap();
            // SAFETY: AVX2 is present; `t` is TABLE bytes, 32-aligned
            let mag = unsafe { fill(q, t.as_mut_ptr() as *mut u8) };
            let d: [f32; 4] = a.d()[i * 4..i * 4 + 4].try_into().unwrap();
            let fits = crate::q1_0::common_scale(&d).filter(|(m, _)| (0..4).map(|k| m[k] as i64 * mag[k] as i64).sum::<i64>() <= 1 << 24);
            steps.push(match fits {
                Some((m, e)) => Step { m: [m[0] | m[1] << 16, m[2] | m[3] << 16], e, d },
                None => Step { m: [0; 2], e: 0.0, d },
            });
        }
        Tables { lines, steps }
    }

    /// Weight blocks on the float path.
    pub fn float_blocks(&self) -> usize {
        self.steps.iter().filter(|s| s.e == 0.0).count()
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn fill(_: &[i8; QK1_0], _: *mut u8) -> [i32; 4] {
    unreachable!("Packed::new answers None here")
}
#[cfg(not(target_arch = "x86_64"))]
unsafe fn group(_: *const u8, _: &Tables, _: &mut [f32; ROWS]) {
    unreachable!("Packed::new answers None here")
}

/// The 32 tables of 128 quants; per q8 block, the largest Σ|q| of a lane.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fill(q: &[i8; QK1_0], out: *mut u8) -> [i32; 4] {
    let bit = |j: i32| _mm256_cmpeq_epi16(
        _mm256_and_si256(_mm256_setr_epi16(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15), _mm256_set1_epi16(1 << j)), _mm256_set1_epi16(1 << j));
    let masks = [bit(0), bit(1), bit(2), bit(3)];
    let split = _mm256_setr_epi8(0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15, 0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15);
    let mut mag = [0i32; 4];
    for (k, q) in q.as_chunks::<QK8_0>().0.iter().enumerate() {
        for (l, q) in q.as_chunks::<4>().0.iter().enumerate() {
            let mut t = _mm256_setzero_si256();
            for (m, &v) in masks.iter().zip(q) {
                let (pos, neg) = (_mm256_set1_epi16(v as i16), _mm256_set1_epi16(v.wrapping_neg() as i16));
                t = _mm256_add_epi16(t, _mm256_blendv_epi8(neg, pos, *m));
            }
            let t = _mm256_permute4x64_epi64(_mm256_shuffle_epi8(t, split), 0b11_01_10_00);
            _mm256_store_si256(out.add((l * 4 + k) * 32) as *mut __m256i, t);
            mag[k] = mag[k].max(q.iter().map(|&v| (v as i32).abs()).sum());
        }
    }
    mag
}

/// `out[r]` = row `32·g0 + r` of the packed matrix · the activation, for whole groups; the bits of `vec_dot`.
pub fn mat_vec(p: &Packed, g0: usize, t: &Tables, out: &mut [f32]) {
    assert!(available());
    assert_eq!(t.steps.len(), p.nb);
    assert_eq!(out.len() % ROWS, 0);
    assert!(g0 + out.len() / ROWS <= p.groups);
    for (g, o) in out.as_chunks_mut::<ROWS>().0.iter_mut().enumerate() {
        // SAFETY: AVX2, FMA, F16C present; the group is inside `p`, the tables have its `nb` blocks
        unsafe { group(p.lines.as_ptr().add((g0 + g) * p.nb * BLOCK / 64) as *const u8, t, o) }
    }
}

/// One matrix of a product: its bytes as stored, packed, and the rows `from..from + out.len()` to compute.
pub struct Part<'a> {
    pub w: &'a [u8],
    pub p: &'a Packed,
    pub from: usize,
    pub out: &'a mut [f32],
}

/// Several matrices by one activation in one wake of the pool. Whole groups by lookup, the other rows by
/// `vec_dot_act`: the bits of `q1_0::mat_vec_par` on each.
pub fn mat_vec_parts_par(pool: &Pool, a: &Q8Act, parts: &mut [Part]) {
    let rb = a.n() / QK1_0 * Q1_0_BYTES;
    let mut jobs = Vec::new();
    for (s, part) in parts.iter().enumerate() {
        let end = part.from + part.out.len();
        assert!(part.p.nb * Q1_0_BYTES == rb && part.w.len() >= end * rb);
        let mut r = part.from;
        while r < end {
            let len = (ROWS - r % ROWS).min(end - r);
            jobs.push((s, r, len));
            r += len;
        }
    }
    let t = a.tables();
    let outs: Vec<usize> = parts.iter_mut().map(|p| p.out.as_mut_ptr() as usize).collect();
    let (next, parts) = (AtomicUsize::new(0), &*parts);
    pool.run(&|_| {
        while let Some(&(s, r, len)) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
            let part = &parts[s];
            // SAFETY: this job alone covers rows r..r + len of part s, inside its output
            let o = unsafe { std::slice::from_raw_parts_mut((outs[s] as *mut f32).add(r - part.from), len) };
            part.p.rows_into(part.w, r, a, t, o);
        }
    });
}

/// Bytes a tile of [`mat_mul_par`] may take, once for the columns' tables and once for the packed rows.
const TILE: usize = 128 << 10;

/// `out[c·rows + r]` = row r · column c, as `q1_0::mat_mul_act_par`, with its bits.
pub fn mat_mul_par(pool: &Pool, w: &[u8], p: &Packed, rows: usize, cols: &[Q8Act], out: &mut [f32]) {
    // a few columns' tables stay in the cache while several groups of rows go by
    let (groups, wide) = ((TILE / (p.nb * BLOCK)).max(1), (TILE / (p.nb * TABLE)).max(1));
    // enough jobs for every worker, however small the matrix
    let groups = groups.min(rows.div_ceil(ROWS).div_ceil(4 * pool.threads()));
    mat_mul_tiled(pool, w, p, rows, cols, out, groups, wide)
}

/// [`mat_mul_par`] with `groups` groups of rows a job and `wide` columns a tile. The order of the groups is all that
/// changes, never the order inside a sum, so any tile gives the same bits.
#[allow(clippy::too_many_arguments)]
fn mat_mul_tiled(pool: &Pool, w: &[u8], p: &Packed, rows: usize, cols: &[Q8Act], out: &mut [f32], groups: usize, wide: usize) {
    let rb = p.nb * Q1_0_BYTES;
    assert!(cols.iter().all(|c| c.n() / QK1_0 == p.nb) && w.len() >= rows * rb && out.len() >= rows * cols.len() && p.rows() <= rows);
    let step = groups.max(1) * ROWS;
    let (made, next, base) = (AtomicUsize::new(0), AtomicUsize::new(0), out.as_mut_ptr() as usize);
    pool.run(&|_| {
        // the tables first, shared out too
        while let Some(c) = cols.get(made.fetch_add(1, Ordering::Relaxed)) {
            c.tables();
        }
        loop {
            let from = next.fetch_add(step, Ordering::Relaxed);
            if from >= rows {
                break;
            }
            for (tile, some) in cols.chunks(wide.max(1)).enumerate() {
                for r in (from..rows.min(from + step)).step_by(ROWS) {
                    for (c, a) in some.iter().enumerate() {
                        let c = tile * wide.max(1) + c;
                        // SAFETY: this job alone covers rows from..from + step of every column, inside `out`
                        let o = unsafe { std::slice::from_raw_parts_mut((base as *mut f32).add(c * rows + r), ROWS.min(rows - r)) };
                        p.rows_into(w, r, a, a.tables(), o);
                    }
                }
            }
        }
    });
}

impl Packed {
    /// Rows `r..r + out.len()`, inside one group of 32: the group by lookup when it is whole and held, else row by row.
    fn rows_into(&self, w: &[u8], r: usize, a: &Q8Act, t: &Tables, out: &mut [f32]) {
        if r.is_multiple_of(ROWS) && out.len() == ROWS && r < self.rows() {
            return mat_vec(self, r / ROWS, t, out);
        }
        let rb = self.nb * Q1_0_BYTES;
        for (i, o) in out.iter_mut().enumerate() {
            *o = vec_dot_act(&w[(r + i) * rb..][..rb], a);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn group(mut w: *const u8, t: &Tables, out: &mut [f32; ROWS]) {
    let low = _mm256_set1_epi8(15);
    let mut acc = [[_mm256_setzero_ps(); 4]; 8];
    let mut tp = t.lines.as_ptr() as *const u8;
    for s in &t.steps {
        let d0: [__m256; 4] = [0, 1, 2, 3].map(|v| _mm256_cvtph_ps(_mm_load_si128(w.add(16 * v) as *const __m128i)));
        let exact = s.e != 0.0;
        let (m01, m23, e) = (_mm256_set1_epi32(s.m[0]), _mm256_set1_epi32(s.m[1]), _mm256_set1_ps(s.e));
        // exact: an f16 times a power of two
        let de: [__m256; 4] = [0, 1, 2, 3].map(|v| _mm256_mul_ps(d0[v], e));
        for (l, acc) in acc.iter_mut().enumerate() {
            let tl = tp.add(l * 128);
            // Σ±q of q8 blocks (2j, 2j+1) as i16 pairs, eight rows per vector, in row order
            let pairs = |j: usize| {
                let b = _mm256_load_si256(w.add(64 + 64 * l + 32 * j) as *const __m256i);
                let (a, b) = (_mm256_and_si256(b, low), _mm256_and_si256(_mm256_srli_epi16(b, 4), low));
                let look = |o: usize, i| _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_load_si128(tl.add(64 * j + o) as *const __m128i)), i);
                let (al, ah, bl, bh) = (look(0, a), look(16, a), look(32, b), look(48, b));
                let (a0, a1) = (_mm256_unpacklo_epi8(al, ah), _mm256_unpackhi_epi8(al, ah));
                let (b0, b1) = (_mm256_unpacklo_epi8(bl, bh), _mm256_unpackhi_epi8(bl, bh));
                [_mm256_unpacklo_epi16(a0, b0), _mm256_unpackhi_epi16(a0, b0), _mm256_unpacklo_epi16(a1, b1), _mm256_unpackhi_epi16(a1, b1)]
            };
            let (x, y) = (pairs(0), pairs(1));
            if exact {
                for v in 0..4 {
                    let i = _mm256_add_epi32(_mm256_madd_epi16(x[v], m01), _mm256_madd_epi16(y[v], m23));
                    acc[v] = _mm256_fmadd_ps(de[v], _mm256_cvtepi32_ps(i), acc[v]);
                }
            } else {
                let (first, second) = (_mm256_set1_epi32(1), _mm256_set1_epi32(1 << 16));
                let d: [__m256; 4] = s.d.map(|d| _mm256_set1_ps(d));
                for v in 0..4 {
                    let f = |p, one| _mm256_cvtepi32_ps(_mm256_madd_epi16(p, one));
                    let mut ab = _mm256_mul_ps(d[0], f(x[v], first));
                    ab = _mm256_fmadd_ps(d[1], f(x[v], second), ab);
                    ab = _mm256_fmadd_ps(d[2], f(y[v], first), ab);
                    ab = _mm256_fmadd_ps(d[3], f(y[v], second), ab);
                    acc[v] = _mm256_fmadd_ps(d0[v], ab, acc[v]);
                }
            }
        }
        w = w.add(BLOCK);
        tp = tp.add(TABLE);
    }
    #[allow(clippy::needless_range_loop)] // v crosses the lanes
    for v in 0..4 {
        // ggml's hsum, eight rows at once: (4+0)+(6+2), (5+1)+(7+3)
        let h = |l: usize| _mm256_add_ps(acc[l + 4][v], acc[l][v]);
        let r = _mm256_add_ps(_mm256_add_ps(h(0), h(2)), _mm256_add_ps(h(1), h(3)));
        _mm256_storeu_ps(out.as_mut_ptr().add(8 * v), r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::q1_0::{quantize_row_q8_0, tests::Rng, vec_dot_act, vec_dot_ref, Q8_0_BYTES};

    fn weights(r: &mut Rng, blocks: usize) -> Vec<u8> {
        let mut w = vec![0u8; blocks * Q1_0_BYTES];
        w.iter_mut().for_each(|b| *b = r.next() as u8);
        for b in w.as_chunks_mut::<Q1_0_BYTES>().0 {
            let sign = if r.next().is_multiple_of(16) { -1.0 } else { 1.0 };
            b[..2].copy_from_slice(&crate::q1_0::f32_to_f16(sign * ((r.f() * 0.05).abs() + 1e-5)).to_le_bytes());
        }
        w
    }

    #[test]
    fn lut_bit_exact_with_ref() {
        if !available() {
            return;
        }
        let pool = Pool::new(2);
        let (mut r, mut float, mut all) = (Rng(47), 0, 0);
        for round in 0..200 {
            let (rows, nb) = (1 + (r.next() % 100) as usize, 1 + (r.next() % 60) as usize);
            let w = weights(&mut r, rows * nb);
            let mut y = vec![0u8; nb * 4 * Q8_0_BYTES];
            match round % 3 {
                0 => quantize_row_q8_0(&(0..nb * 128).map(|_| r.act()).collect::<Vec<_>>(), &mut y),
                1 => quantize_row_q8_0(&(0..nb * 128).map(|_| r.f()).collect::<Vec<_>>(), &mut y),
                // any quant, −128 often; zero, subnormal, infinite and negative scales
                _ => {
                    y.iter_mut().for_each(|b| *b = r.next() as u8);
                    for b in y.as_chunks_mut::<Q8_0_BYTES>().0 {
                        let h = match r.next() % 6 { 0 => 0, 1 => (r.next() % 1024) as u16, 2 => 0x7c00, _ => 0x2000 + (r.next() % 0x900) as u16 };
                        b[..2].copy_from_slice(&(h | if r.next().is_multiple_of(16) { 0x8000 } else { 0 }).to_le_bytes());
                        if r.next().is_multiple_of(2) {
                            b[2..].iter_mut().step_by(5).for_each(|q| *q = 0x80);
                        }
                    }
                }
            }
            let a = Q8Act::from_q8_0(nb * 128, &y);
            let Some(p) = Packed::new(&pool, &w, rows, nb * 128) else {
                assert!(rows < 32);
                continue;
            };
            let t = a.tables();
            assert_eq!(p.rows(), rows / 32 * 32);
            let mut out = vec![0.0f32; p.rows()];
            mat_vec(&p, 0, t, &mut out);
            for (i, o) in out.iter().enumerate() {
                let want = vec_dot_ref(nb * 128, &w[i * nb * Q1_0_BYTES..], &y);
                assert!(o.to_bits() == want.to_bits() || (o.is_nan() && want.is_nan()), "round {round} row {i}: {o} want {want}");
            }
            float += t.float_blocks();
            all += nb;
        }
        assert!(float > 0 && float < all, "both paths must have run: {float} of {all}");
    }

    /// Through the pool: several matrices, a first row the card's share leaves anywhere, rows past the last group, and
    /// a prompt's columns; each against the unpacked products.
    #[test]
    fn packed_products_match_unpacked() {
        if !available() {
            return;
        }
        let mut r = Rng(11);
        for th in [1, 3] {
            let pool = Pool::new(th);
            for (rows, nb) in [(32, 1), (33, 5), (100, 32), (257, 7)] {
                let (n, rb) = (nb * 128, nb * Q1_0_BYTES);
                let (w0, w1) = (weights(&mut r, rows * nb), weights(&mut r, rows * nb));
                let (p0, p1) = (Packed::new(&pool, &w0, rows, n).unwrap(), Packed::new(&pool, &w1, rows, n).unwrap());
                let cols: Vec<Q8Act> = (0..5).map(|_| Q8Act::quantize(&(0..n).map(|_| r.act()).collect::<Vec<_>>())).collect();
                for from in [0, 1, 31, 32] {
                    let (mut a, mut b, mut want) = (vec![0.0f32; rows - from], vec![0.0f32; rows], vec![0.0f32; rows]);
                    mat_vec_parts_par(&pool, &cols[0], &mut [Part { w: &w0, p: &p0, from, out: &mut a }, Part { w: &w1, p: &p1, from: 0, out: &mut b }]);
                    crate::q1_0::mat_vec(&w0[from * rb..], rows - from, &cols[0], &mut want);
                    assert!(a.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{rows} rows from {from}");
                    crate::q1_0::mat_vec(&w1, rows, &cols[0], &mut want);
                    assert!(b.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{rows} rows, second matrix");
                }
                let (mut a, mut want) = (vec![0.0f32; rows * 5], vec![0.0f32; rows * 5]);
                mat_mul_par(&pool, &w0, &p0, rows, &cols, &mut a);
                crate::q1_0::mat_mul_act(&w0, rows, &cols, &mut want);
                assert!(a.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{rows} rows, five columns");
                for (groups, wide) in [(1, 1), (1, 5), (2, 2), (3, 4), (99, 99)] {
                    a.fill(f32::NAN);
                    mat_mul_tiled(&pool, &w0, &p0, rows, &cols, &mut a, groups, wide);
                    assert!(a.iter().zip(&want).all(|(x, y)| x.to_bits() == y.to_bits()), "{rows} rows, tiles of {groups} by {wide}");
                }
            }
        }
    }

    /// A prompt: 64 columns by the panels of four and by lookup, one thread.
    #[test]
    #[ignore = "timing; --release"]
    fn bench_q1_0_lut_prefill() {
        let (mut r, pool) = (Rng(5), Pool::new(1));
        for (rows, n) in [(512, 2048), (1024, 4096), (512, 12288)] {
            let w = weights(&mut r, rows * n / 128);
            let xs: Vec<Vec<f32>> = (0..64).map(|_| (0..n).map(|_| r.f()).collect()).collect();
            let p = Packed::new(&pool, &w, rows, n).unwrap();
            let (mut x, mut y, mut best) = (vec![0.0f32; rows * 64], vec![0.0f32; rows * 64], [f64::MAX; 2]);
            for _ in 0..7 {
                let cols: Vec<Q8Act> = xs.iter().map(|x| Q8Act::quantize(x)).collect();
                let t0 = std::time::Instant::now();
                crate::q1_0::mat_mul_act(&w, rows, &cols, &mut x);
                let t1 = std::time::Instant::now();
                mat_mul_par(&pool, &w, &p, rows, &cols, &mut y);
                let t2 = std::time::Instant::now();
                best = [best[0].min((t1 - t0).as_secs_f64()), best[1].min((t2 - t1).as_secs_f64())];
            }
            assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
            let ns = |s: f64| s * 1e9 / (rows * n / 32 * 64) as f64;
            eprintln!("{rows}x{n}, 64 columns: panels {:.2}, lookup {:.2} ns per 32 weights, tables included: {:.2}x", ns(best[0]), ns(best[1]), best[0] / best[1]);
        }
    }

    /// Which tile is fastest for a prompt of 64 columns; `(1, 64)` is 0.4.7's order. `BANKML_THREADS`, default 1.
    #[test]
    #[ignore = "timing; --release"]
    fn bench_q1_0_lut_tiles() {
        let th = std::env::var("BANKML_THREADS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
        let (mut r, pool) = (Rng(5), Pool::new(th));
        for (rows, n) in [(4096, 4096), (12288, 4096), (4096, 12288)] {
            let w = weights(&mut r, rows * n / 128);
            let xs: Vec<Vec<f32>> = (0..64).map(|_| (0..n).map(|_| r.f()).collect()).collect();
            let p = Packed::new(&pool, &w, rows, n).unwrap();
            let tiles = [(1, 64), (1, 4), (4, 2), (4, 4), (4, 8), (8, 2), (8, 4), (8, 8), (16, 4), (16, 8)];
            let (mut y, mut best, mut first) = (vec![0.0f32; rows * 64], [f64::MAX; 10], None);
            for _ in 0..5 {
                for (b, &(g, c)) in best.iter_mut().zip(&tiles) {
                    let cols: Vec<Q8Act> = xs.iter().map(|x| Q8Act::quantize(x)).collect();
                    let t0 = std::time::Instant::now();
                    mat_mul_tiled(&pool, &w, &p, rows, &cols, &mut y, g, c);
                    *b = b.min(t0.elapsed().as_secs_f64());
                    let bits: Vec<u32> = y.iter().map(|v| v.to_bits()).collect();
                    assert_eq!(first.get_or_insert_with(|| bits.clone()), &bits);
                }
            }
            for (b, (g, c)) in best.iter().zip(&tiles) {
                eprintln!("{rows}x{n}, {th} threads, {g} groups by {c} columns: {:.1} ms, {:.2}x", b * 1e3, best[0] / b);
            }
        }
    }

    #[test]
    #[ignore = "timing; --release"]
    fn bench_q1_0_lut() {
        let mut r = Rng(5);
        for (rows, n) in [(512, 2048), (512, 4096), (512, 12288)] {
            let w = weights(&mut r, rows * n / 128);
            let a = Q8Act::quantize(&(0..n).map(|_| r.f()).collect::<Vec<_>>());
            let p = Packed::new(&Pool::new(1), &w, rows, n).unwrap();
            let (mut x, mut y, mut best) = (vec![0.0f32; rows], vec![0.0f32; rows], [f64::MAX; 3]);
            let mut float = 0;
            for _ in 0..40 {
                let t0 = std::time::Instant::now();
                for (i, o) in x.iter_mut().enumerate() {
                    *o = vec_dot_act(&w[i * n / 128 * Q1_0_BYTES..][..n / 128 * Q1_0_BYTES], &a);
                }
                let t1 = std::time::Instant::now();
                let t = Tables::new(&a);
                let t2 = std::time::Instant::now();
                mat_vec(&p, 0, &t, &mut y);
                let t3 = std::time::Instant::now();
                float = t.float_blocks();
                for (b, d) in best.iter_mut().zip([t1 - t0, t2 - t1, t3 - t2]) {
                    *b = b.min(d.as_secs_f64() * 1e6);
                }
            }
            assert!(x.iter().zip(&y).all(|(a, b)| a.to_bits() == b.to_bits()));
            eprintln!("{rows}x{n}: row kernel {:.0} µs, lookup {:.0} µs + tables {:.1} µs: {:.2}x ({float} of {} blocks on the float path)",
                      best[0], best[2], best[1], best[0] / best[2], n / 128);
        }
    }
}
