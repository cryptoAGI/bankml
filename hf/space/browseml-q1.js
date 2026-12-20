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
// The same kernel is here a second time as a WebGL 2 fragment shader (GLSL ES 3.00), for the browsers that offer no
// WebGPU adapter: one pixel per row, integer textures in, the product's bits out. The same rule holds for it.
// The page's card test calls `verify` / `verifyGL`. No answer is computed here: a card's share of the engine's rows
// goes through the engine's own WebGPU backend (browseml-gpu-host.js), which tests the card itself before using it.
// Record: testing/partial/0.5.0-webgpu-q1.txt.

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

// every case through a kernel, every row's bits against the CPU kernel's
// `repeats` > 0 also MEASURES: each case runs that many more times, every run's bits checked again, and the times are
// kept (res.timing). A time is one matVec: the data sent to the card, the kernel run, the result read back.
async function compare(kernel, cases, repeats = 0) {
  const res = { ok: true, rows: 0, differing: 0, ms: 0, lines: [], first: null, timing: null };
  const timing = [];
  for (const c of cases) {
    const { out, ms } = await kernel.matVec(c);
    const got = new Uint32Array(out.buffer, out.byteOffset, c.rows), want = new Uint32Array(c.cpu.buffer, c.cpu.byteOffset, c.rows);
    let bad = 0;
    for (let r = 0; r < c.rows; r++) if (got[r] !== want[r]) { bad++; if (!res.first) res.first = { case: `${c.rows}×${c.nb * 128}`, row: r, card: out[r], cpu: c.cpu[r], card_bits: got[r].toString(16), cpu_bits: want[r].toString(16) }; }
    res.rows += c.rows; res.differing += bad; res.ms += ms; if (bad) res.ok = false;
    res.lines.push(`q1_0_mat_vec ${c.rows}×${c.nb * 128}${c.layer ? " (layer-shaped)" : ""}: ${c.rows - bad} of ${c.rows} rows bit-exact (${ms.toFixed(2)} ms)`);
    if (repeats > 0) {
      const t = [];
      for (let i = 0; i < repeats; i++) {
        const again = await kernel.matVec(c), g = new Uint32Array(again.out.buffer, again.out.byteOffset, c.rows);
        for (let r = 0; r < c.rows; r++) if (g[r] !== want[r]) { res.ok = false; res.differing++; if (!res.first) res.first = { case: `${c.rows}×${c.nb * 128} (run ${i + 2})`, row: r, card: again.out[r], cpu: c.cpu[r], card_bits: g[r].toString(16), cpu_bits: want[r].toString(16) }; }
        t.push(again.ms);
      }
      t.sort((a, b) => a - b);
      const best = t[0], median = t[t.length >> 1], weights = c.rows * c.nb * 128;
      timing.push({ shape: `${c.rows}×${c.nb * 128}${c.layer ? " layer" : ""}`, rows: c.rows, weights, first_ms: ms, best_ms: best, median_ms: median, worst_ms: t[t.length - 1] });
    }
  }
  if (timing.length) {
    const rows = timing.reduce((a, x) => a + x.rows, 0), weights = timing.reduce((a, x) => a + x.weights, 0);
    const best = timing.reduce((a, x) => a + x.best_ms, 0), median = timing.reduce((a, x) => a + x.median_ms, 0);
    res.timing = { repeats, cases: timing, rows, weights, best_ms: best, median_ms: median,
      rows_per_s: median > 0 ? rows / (median / 1000) : null, weights_per_s: median > 0 ? weights / (median / 1000) : null };
  }
  return res;
}

/**
 * The on-card oracle through WebGPU: the kernel against the CPU kernel's recorded products, bit for bit, case by case.
 * Returns { ok, rows, differing, ms, lines, first } — `first` names the first row that differs, with both values' bits.
 */
export async function verify(device, cases, repeats = 0) { return compare(await open(device), cases, repeats); }

// ── the same kernel through WebGL 2 ──────────────────────────────────────────────────────────────────────────────
const TEX_W = 2048;   // inputs are laid out TEX_W values to a texture line
const OUT_W = 64;     // one pixel per row, OUT_W rows of the matrix to a line of the target

export const GLSL_VERT = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;

export const GLSL = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp isampler2D;
uniform usampler2D WD;     // weight scales (f32 bits), one per 128-weight block
uniform usampler2D WBITS;  // weight signs, four words per block
uniform usampler2D AD;     // activation scales (f32 bits), one per 32
uniform isampler2D AQ;     // activation quants, four i8 to a word
uniform int nb;            // blocks per row
uniform uint zero;         // 0 at run time: see kept
out uint o;                // the product's bits

uint  getu(usampler2D t, int i) { return texelFetch(t, ivec2(i % ${TEX_W}, i / ${TEX_W}), 0).r; }
int   geti(isampler2D t, int i) { return texelFetch(t, ivec2(i % ${TEX_W}, i / ${TEX_W}), 0).r; }

// a float the compiler knows nothing about (as in the WGSL): its bits xor a zero that arrives at run time
float kept(float x) { return uintBitsToFloat(floatBitsToUint(x) ^ zero); }

void two_sum(float a, float b, out float s, out float e) {
  s = kept(a + b);
  float bb = kept(s - a);
  float sb = kept(s - bb);
  float ea = kept(a - sb);
  float eb = kept(b - bb);
  e = kept(ea + eb);
}

float fma_exact(float a, float b, float c) {
  float bhi = uintBitsToFloat(floatBitsToUint(b) & 0xFFFFF000u);
  float blo = kept(b - bhi);
  float uh, ul, th, tl, v, ve;
  two_sum(kept(a * bhi), kept(a * blo), uh, ul);
  two_sum(c, uh, th, tl);
  two_sum(tl, ul, v, ve);
  uint vb = floatBitsToUint(v);
  if ((vb & 1u) == 0u && ve != 0.0) { vb = ((v > 0.0) == (ve > 0.0)) ? vb + 1u : vb - 1u; }
  return kept(th + uintBitsToFloat(vb));
}

void main() {
  ivec2 px = ivec2(gl_FragCoord.xy);
  int r = px.y * ${OUT_W} + px.x;
  float acc[8]; float ab[8];
  for (int l = 0; l < 8; l++) { acc[l] = 0.0; ab[l] = 0.0; }
  for (int i = 0; i < nb; i++) {
    int blk = r * nb + i;
    float d0 = uintBitsToFloat(getu(WD, blk));
    for (int k = 0; k < 4; k++) {
      uint w = getu(WBITS, blk * 4 + k);
      int sub = i * 4 + k;
      float d1 = uintBitsToFloat(getu(AD, sub));
      for (int l = 0; l < 8; l++) {
        int qw = geti(AQ, sub * 8 + l);
        int s = 0;
        for (int e = 0; e < 4; e++) {
          int q = (qw << (24 - 8 * e)) >> 24;                       // byte e, sign-extended
          bool plus = ((w >> uint(4 * l + e)) & 1u) == 1u;
          s += plus ? q : (q == -128 ? q : -q);                     // +q, or −q with ggml's i8 wrap at −128
        }
        float sf = float(s);
        if (k == 0) { ab[l] = kept(d1 * sf); } else { ab[l] = kept(kept(d1 * sf) + ab[l]); }
      }
    }
    for (int l = 0; l < 8; l++) { acc[l] = fma_exact(d0, ab[l], acc[l]); }
  }
  float sum = kept(kept(kept(acc[0] + acc[4]) + kept(acc[2] + acc[6])) + kept(kept(acc[1] + acc[5]) + kept(acc[3] + acc[7])));
  o = floatBitsToUint(sum);
}`;

/**
 * The kernel on a WebGL 2 context (one of its own if none is given). `matVec` takes what the WebGPU one takes and
 * returns { out: Float32Array(rows), ms }. `close()` gives the context back.
 */
export function openGL(gl = null) {
  const own = !gl;
  if (own) { const c = typeof OffscreenCanvas !== "undefined" ? new OffscreenCanvas(1, 1) : document.createElement("canvas"); gl = c.getContext("webgl2", { antialias: false, depth: false, stencil: false }); }
  if (!gl) throw new Error("this browser gives no WebGL 2");
  const sh = (type, src) => { const x = gl.createShader(type); gl.shaderSource(x, src); gl.compileShader(x); if (!gl.getShaderParameter(x, gl.COMPILE_STATUS)) throw new Error("the card refused the 1-bit kernel: " + gl.getShaderInfoLog(x)); return x; };
  const prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, GLSL_VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, GLSL)); gl.linkProgram(prog);
  if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("the card refused the 1-bit kernel: " + gl.getProgramInfoLog(prog));
  if (gl.getParameter(gl.MAX_TEXTURE_SIZE) < TEX_W) throw new Error("the card's textures are too small for the kernel's inputs");
  const tex = (unit, internal, width, height, format, type, data) => {
    const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data); return t;
  };
  // a typed array laid out TEX_W to a line, padded to whole lines; floats go in as their bits
  const input = (unit, data, signed) => {
    const lines = Math.max(1, Math.ceil(data.length / TEX_W));
    if (lines > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw new Error("the matrix is larger than the card's textures");
    const Type = signed ? Int32Array : Uint32Array, padded = new Type(lines * TEX_W);
    padded.set(new Type(data.buffer, data.byteOffset, data.length));
    return tex(unit, signed ? gl.R32I : gl.R32UI, TEX_W, lines, gl.RED_INTEGER, signed ? gl.INT : gl.UNSIGNED_INT, padded);
  };
  return {
    async matVec({ wd, wbits, ad, aq, rows, nb }) {
      if (wd.length < rows * nb || wbits.length < rows * nb * 4 || ad.length < nb * 4 || aq.length < nb * 32) throw new Error("the arrays are shorter than rows × blocks needs");
      const t0 = performance.now();
      const lines = Math.ceil(rows / OUT_W);
      const made = [input(0, wd, false), input(1, wbits, false), input(2, ad, false), input(3, aq, true)];
      const target = tex(4, gl.R32UI, OUT_W, lines, gl.RED_INTEGER, gl.UNSIGNED_INT, null); made.push(target);
      const fb = gl.createFramebuffer();
      try {
        gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
        gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
        if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("the card gives no integer target to draw into");
        gl.useProgram(prog);
        ["WD", "WBITS", "AD", "AQ"].forEach((n, i) => gl.uniform1i(gl.getUniformLocation(prog, n), i));
        gl.uniform1i(gl.getUniformLocation(prog, "nb"), nb); gl.uniform1ui(gl.getUniformLocation(prog, "zero"), 0);
        gl.viewport(0, 0, OUT_W, lines); gl.enable(gl.SCISSOR_TEST);
        const px = new Uint32Array(OUT_W * lines * 4);
        const t1 = performance.now();
        // a few lines of the target to a draw, so no single draw holds the card for long
        for (let y = 0; y < lines; y += 4) {
          const h = Math.min(4, lines - y);
          gl.scissor(0, y, OUT_W, h); gl.drawArrays(gl.TRIANGLES, 0, 3);
          gl.readPixels(0, y, OUT_W, h, gl.RGBA_INTEGER, gl.UNSIGNED_INT, px.subarray(y * OUT_W * 4));
          if (lines > 8) await new Promise((r) => setTimeout(r, 0));
        }
        const ms = performance.now() - t1;
        if (gl.isContextLost()) throw new Error("the card dropped the WebGL context during the run");
        const e = gl.getError(); if (e) throw new Error("WebGL error " + e);
        const bits = new Uint32Array(rows); for (let r = 0; r < rows; r++) bits[r] = px[r * 4];
        return { out: new Float32Array(bits.buffer), ms, ms_with_upload: performance.now() - t0 };
      } finally { gl.disable(gl.SCISSOR_TEST); gl.bindFramebuffer(gl.FRAMEBUFFER, null); gl.deleteFramebuffer(fb); made.forEach((t) => gl.deleteTexture(t)); }
    },
    close() { gl.deleteProgram(prog); if (own) { const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext(); } },
  };
}

/** The on-card oracle through WebGL 2: the same comparison, the same result shape as `verify`. */
export async function verifyGL(cases, gl = null, repeats = 0) {
  const kernel = openGL(gl);
  try { return await compare(kernel, cases, repeats); } finally { kernel.close(); }
}
