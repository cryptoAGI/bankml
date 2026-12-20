// SPDX-License-Identifier: MIT OR Apache-2.0
// bankML's 1-bit (Q1_0) matrix–vector kernel as a WebGPU compute shader, and the oracle that gates its use.
//
// The shader performs bankML's CPU kernel's float operations in the CPU's order (q1_0::vec_dot_ref, and so ggml's),
// as bankML's Vulkan kernel does (bankML/gpu/kernels.rs q1_0_mat_vec): one invocation per output row; per
// 128-weight block, four 32-element sub-blocks; per sub-block, eight lanes each sum ±q over four elements in integers
// (an i8 −128 negates to −128, as in ggml); per lane ab = d1·s on the first sub-block and d1·s + ab after (the
// product is exact in f32, so fused or not it rounds once); acc = fma(d0, ab, acc) built exactly from multiplies
// and adds (WGSL may or may not fuse fma, and a card may not fuse it either); then (a0+a4 + a2+a6) + (a1+a5 + a3+a7).
//
// WGSL lets an implementation reassociate and fuse floating-point operations, so the source alone proves nothing:
// a card is trusted only after `verify` has compared every row with the CPU kernel's bits on that card.
// Nothing in the page calls this module yet: browseML computes on the CPU. Record: testing/partial/0.5.0-webgpu-q1.txt.

/** Invocations per workgroup: dispatch ceil(rows / 64) workgroups. */
export const LOCAL_SIZE = 64;

export const WGSL = `
struct Shape { rows: u32, nb: u32, zero: u32 }
@group(0) @binding(0) var<storage, read> wd: array<f32>;        // weight scales, one per 128-weight block
@group(0) @binding(1) var<storage, read> wbits: array<u32>;     // weight signs, four words per block
@group(0) @binding(2) var<storage, read> ad: array<f32>;        // activation scales, one per 32
@group(0) @binding(3) var<storage, read> aq: array<i32>;        // activation quants, four i8 to a word
@group(0) @binding(4) var<storage, read_write> o: array<f32>;   // one product per row
@group(0) @binding(5) var<uniform> shape: Shape;

// A float the compiler knows nothing about: its bits xor a zero that arrives at run time. WGSL has no way to forbid
// reassociation or fusion, and an optimizer that may assume real arithmetic folds TwoSum's (a + b) − a to b; it
// cannot fold what it cannot see through.
fn kept(x: f32) -> f32 { return bitcast<f32>(bitcast<u32>(x) ^ shape.zero); }

// Knuth's TwoSum: x = a + b rounded, y = the exact error
fn two_sum(a: f32, b: f32) -> vec2<f32> {
  let s = kept(a + b);
  let bb = kept(s - a);
  let sb = kept(s - bb);
  let ea = kept(a - sb);
  let eb = kept(b - bb);
  return vec2<f32>(s, kept(ea + eb));
}

// A correctly rounded fma(a, b, c) from plain multiplies and adds. a carries at most 12 significant bits (an f16
// value does): b is split into two 12-bit halves so both partial products are exact, TwoSum keeps every rounding
// error, and Boldo and Melquiond's RN(th + RO(tl + ul)) (rounding to odd, 2008) gives the single rounding.
fn fma_exact(a: f32, b: f32, c: f32) -> f32 {
  let bhi = bitcast<f32>(bitcast<u32>(b) & 0xFFFFF000u);
  let blo = kept(b - bhi);
  let u = two_sum(kept(a * bhi), kept(a * blo));
  let t = two_sum(c, u.x);
  let v = two_sum(t.y, u.y);
  let vb = bitcast<u32>(v.x);
  let fix = ((vb & 1u) == 0u) && (v.y != 0.0);
  let away = (v.x > 0.0) == (v.y > 0.0);
  let vo = select(vb, select(vb - 1u, vb + 1u, away), fix);
  return kept(t.x + bitcast<f32>(vo));
}

@compute @workgroup_size(${LOCAL_SIZE})
fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= shape.rows) { return; }
  var acc: array<f32, 8>;
  for (var i = 0u; i < shape.nb; i++) {
    let blk = r * shape.nb + i;
    let d0 = wd[blk];
    var ab: array<f32, 8>;
    for (var k = 0u; k < 4u; k++) {
      let w = wbits[blk * 4u + k];
      let sub = i * 4u + k;
      let d1 = ad[sub];
      for (var l = 0u; l < 8u; l++) {
        let qw = aq[sub * 8u + l];
        var s = 0i;
        for (var e = 0u; e < 4u; e++) {
          let q = (qw << (24u - 8u * e)) >> 24u;                 // byte e, sign-extended
          let plus = ((w >> (4u * l + e)) & 1u) == 1u;
          s += select(select(-q, q, q == -128i), q, plus);        // +q, or −q with ggml's i8 wrap at −128
        }
        let sf = f32(s);
        if (k == 0u) { ab[l] = d1 * sf; } else { ab[l] = d1 * sf + ab[l]; }
      }
    }
    for (var l = 0u; l < 8u; l++) { acc[l] = fma_exact(d0, ab[l], acc[l]); }
  }
  o[r] = ((acc[0] + acc[4]) + (acc[2] + acc[6])) + ((acc[1] + acc[5]) + (acc[3] + acc[7]));
}`;

/**
 * The kernel on a GPUDevice. `matVec` takes the packed arrays bankML's kernels take (kernels::pack_q1_0, pack_act):
 * wd Float32Array(rows·nb), wbits Uint32Array(rows·nb·4), ad Float32Array(nb·4), aq Int32Array(nb·32).
 * It returns { out: Float32Array(rows), ms } with the read back included in the time.
 */
export async function open(device) {
  device.pushErrorScope("validation");
  const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: WGSL }), entryPoint: "main" } });
  const err = await device.popErrorScope();
  if (err) throw new Error("the card refused the 1-bit kernel: " + err.message);
  const upload = (data, usage) => { const b = device.createBuffer({ size: Math.max(4, data.byteLength), usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
  return {
    async matVec({ wd, wbits, ad, aq, rows, nb }) {
      if (wd.length < rows * nb || wbits.length < rows * nb * 4 || ad.length < nb * 4 || aq.length < nb * 32) throw new Error("the arrays are shorter than rows × blocks needs");
      const t0 = performance.now();
      const ins = [upload(wd, GPUBufferUsage.STORAGE), upload(wbits, GPUBufferUsage.STORAGE), upload(ad, GPUBufferUsage.STORAGE), upload(aq, GPUBufferUsage.STORAGE)];
      const out = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      const back = device.createBuffer({ size: rows * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      const shape = upload(new Uint32Array([rows, nb, 0, 0]), GPUBufferUsage.UNIFORM);
      try {
        device.pushErrorScope("validation");
        const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [...ins, out, shape].map((buffer, binding) => ({ binding, resource: { buffer } })) });
        const t1 = performance.now();
        const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
        pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(rows / LOCAL_SIZE)); pass.end();
        enc.copyBufferToBuffer(out, 0, back, 0, rows * 4);
        device.queue.submit([enc.finish()]);
        await back.mapAsync(GPUMapMode.READ);
        const got = new Float32Array(back.getMappedRange().slice(0)); back.unmap();
        const e = await device.popErrorScope();
        if (e) throw new Error("the card refused the run: " + e.message);
        return { out: got, ms: performance.now() - t1, ms_with_upload: performance.now() - t0 };
      } finally { for (const b of [...ins, out, back, shape]) b.destroy(); }
    },
  };
}

/**
 * The cases bankML's Rust test wrote (q1_0_vectors_for_webgpu): the packed inputs and the CPU kernel's products.
 * Layout, little-endian: "BKQ1VEC1", u32 cases; per case u32 rows, nb, layer-shaped, then wd, wbits, ad, aq, cpu.
 */
export function parseVectors(buffer) {
  const head = new Uint8Array(buffer, 0, 8);
  if (new TextDecoder().decode(head) !== "BKQ1VEC1") throw new Error("not a file of Q1_0 vectors");
  const dv = new DataView(buffer);
  let at = 8;
  const u32 = () => { const v = dv.getUint32(at, true); at += 4; return v; };
  const take = (Type, n) => { const a = new Type(buffer.slice(at, at + n * 4)); at += n * 4; return a; };
  const cases = [];
  for (let n = u32(); n > 0; n--) {
    const rows = u32(), nb = u32(), layer = u32() === 1;
    cases.push({ rows, nb, layer, wd: take(Float32Array, rows * nb), wbits: take(Uint32Array, rows * nb * 4), ad: take(Float32Array, nb * 4), aq: take(Int32Array, nb * 32), cpu: take(Float32Array, rows) });
  }
  if (at !== buffer.byteLength) throw new Error("the file of vectors is longer than its cases");
  return cases;
}

/**
 * The on-card oracle: the kernel against the CPU kernel's recorded products, bit for bit, case by case.
 * Returns { ok, rows, differing, lines, first } — `first` names the first row that differs, with both values' bits.
 */
export async function verify(device, cases) {
  const kernel = await open(device);
  const res = { ok: true, rows: 0, differing: 0, lines: [], first: null };
  for (const c of cases) {
    const { out, ms } = await kernel.matVec(c);
    const got = new Uint32Array(out.buffer), want = new Uint32Array(c.cpu.buffer);
    let bad = 0;
    for (let r = 0; r < c.rows; r++) if (got[r] !== want[r]) { bad++; if (!res.first) res.first = { case: `${c.rows}×${c.nb * 128}`, row: r, card: out[r], cpu: c.cpu[r], card_bits: got[r].toString(16), cpu_bits: want[r].toString(16) }; }
    res.rows += c.rows; res.differing += bad; if (bad) res.ok = false;
    res.lines.push(`q1_0_mat_vec ${c.rows}×${c.nb * 128}${c.layer ? " (layer-shaped)" : ""}: ${c.rows - bad} of ${c.rows} rows bit-exact (${ms.toFixed(2)} ms)`);
  }
  return res;
}
