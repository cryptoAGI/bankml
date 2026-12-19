// SPDX-License-Identifier: MIT OR Apache-2.0
//! Writes Q1_0 weights, a quantized activation and bankML's own CPU answers (q1_0::mat_vec) for a card to be checked against.
use bankml::q1_0::{f32_to_f16, mat_vec, Q8Act, Q1_0_BYTES, QK1_0};
use std::io::Write;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (rows, n, dir): (usize, usize, &str) = (a[1].parse().unwrap(), a[2].parse().unwrap(), &a[3]);
    let mut s = 0x9e3779b97f4a7c15u64 ^ n as u64 ^ if a.len() > 4 { 0 } else { (rows as u64) << 20 };
    let mut next = || { s ^= s << 13; s ^= s >> 7; s ^= s << 17; s };
    let rb = n / QK1_0 * Q1_0_BYTES;
    let mut w = vec![0u8; rows * rb];
    let real = a.len() > 4;
    if real { w = std::fs::read(&a[4]).unwrap(); assert_eq!(w.len(), rows * rb); }
    for b in w.chunks_mut(Q1_0_BYTES) {
        if real { break; }
        let d = 0.004 + (next() % 10_000) as f32 * 4e-6; // scales as a layer's: a few thousandths
        b[..2].copy_from_slice(&f32_to_f16(d).to_le_bytes());
        for x in &mut b[2..] { *x = next() as u8; }
    }
    // activations with a layer's shape: mostly small, a few large (and so a few -128/127 after quantizing)
    let x: Vec<f32> = (0..n).map(|_| { let u = (next() % 2_000_001) as f32 / 1e6 - 1.0; let big = next() % 97 == 0; u * u * u * if big { 40.0 } else { 3.0 } }).collect();
    let act = Q8Act::quantize(&x);
    let mut y = vec![0f32; rows];
    let t = std::time::Instant::now();
    mat_vec(&w, rows, &act, &mut y);
    let ms = t.elapsed().as_secs_f64() * 1e3;
    let put = |name: &str, bytes: &[u8]| std::fs::File::create(format!("{dir}/{name}")).unwrap().write_all(bytes).unwrap();
    if !real { put("w.bin", &w); }
    put("qs.bin", &act.qs().iter().map(|&q| q as u8).collect::<Vec<_>>());
    put("d.bin", &act.d().iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    put("y.bin", &y.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
    println!("{rows}x{n}: bankML CPU mat_vec, 1 thread, {ms:.3} ms; has -128: {}", act.qs().contains(&i8::MIN));
}
