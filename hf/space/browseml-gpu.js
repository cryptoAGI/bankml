// SPDX-License-Identifier: MIT OR Apache-2.0
// browseML and the graphics card of the device it runs on. What it does: reads the card the browser offers (WebGPU's
// adapter for a power preference, and WebGL's name for it), says what the card could hold, and on request runs a
// check on it: one compute shader whose every result is compared with the processor's.
// What it does NOT do: compute an answer. browseML's engine is WebAssembly on the CPU; no token comes from the card.
// The check is integer arithmetic (sign bits, xor, population count), so "the same" is exact on any card. It shows
// that compute shaders run correctly here, the condition for a 1-bit kernel on the card. It is not bankML's kernel,
// whose sums are in floating point and need their own oracle before any card may give a token.
// Everything is read in this browser and stays in it.

export const POWER = ["high-performance", "low-power"];

/** WebGL's name for the card, or null (no WebGL, or the browser keeps the name back). */
export function webglName() {
  try {
    const gl = document.createElement("canvas").getContext("webgl");
    if (!gl) return null;
    const ext = gl.getExtension("WEBGL_debug_renderer_info");
    const n = String(ext ? gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) : gl.getParameter(gl.RENDERER) || "");
    return n.replace(/^ANGLE \((.*)\)$/, "$1") || null;
  } catch { return null; }
}

async function adapterFor(power) {
  if (!navigator.gpu) return { adapter: null, reason: "this browser has no WebGPU" };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: POWER.includes(power) ? power : POWER[0] });
    return adapter ? { adapter, reason: null } : { adapter: null, reason: "WebGPU is here, but the browser offers no adapter (switched off, or the card is on its blocklist)" };
  } catch (e) { return { adapter: null, reason: "the browser refused an adapter: " + (e.message || e) }; }
}

/**
 * What the browser says of the card, for a power preference. `modelBytes`: the size the model's weights would need
 * in one buffer, to say whether the card's limits would hold them.
 */
export async function detect(power = POWER[0], modelBytes = 0) {
  const out = { power, webgl: webglName(), webgpu: false, reason: null, adapter: null, f16: false, limits: null, holdsModel: null, software: null };
  const { adapter, reason } = await adapterFor(power);
  if (!adapter) { out.reason = reason; return out; }
  out.webgpu = true;
  let info = adapter.info || null;
  if (!info && adapter.requestAdapterInfo) { try { info = await adapter.requestAdapterInfo(); } catch { /* kept back */ } }
  out.adapter = { vendor: (info && info.vendor) || "", architecture: (info && info.architecture) || "", device: (info && info.device) || "", description: (info && info.description) || "" };
  out.software = !!(adapter.isFallbackAdapter || (info && info.isFallbackAdapter));
  out.f16 = adapter.features.has("shader-f16");
  const L = adapter.limits;
  out.limits = { maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup };
  if (modelBytes) out.holdsModel = L.maxBufferSize >= modelBytes && L.maxStorageBufferBindingSize >= modelBytes;
  return out;
}

/** One line for the card: its name as far as the browser gives it. */
export function nameOf(d) {
  if (!d) return "not read";
  const a = d.adapter, bits = a ? [a.vendor, a.architecture, a.device || a.description].filter(Boolean).join(" ") : "";
  return bits || d.webgl || (d.webgpu ? "a card the browser does not name" : "none reported");
}

// ── the check ────────────────────────────────────────────────────────────────────────────────────────────────
// rows of 2048 sign bits against one vector of 2048 sign bits: out[r] = 2048 − 2·popcount(w[r] xor x), the dot product
// of two ±1 vectors. Integers only: every card must give the processor's result, bit for bit.
const WORDS = 64, ROWS = 4096;
const SHADER = `
@group(0) @binding(0) var<storage, read> w: array<u32>;
@group(0) @binding(1) var<storage, read> x: array<u32>;
@group(0) @binding(2) var<storage, read_write> o: array<i32>;
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) g: vec3<u32>) {
  let r = g.x;
  if (r >= arrayLength(&o)) { return; }
  var s = 0u;
  for (var i = 0u; i < ${WORDS}u; i++) { s += countOneBits(w[r * ${WORDS}u + i] ^ x[i]); }
  o[r] = ${WORDS * 32} - 2 * i32(s);
}`;
const pop = (v) => { v -= (v >>> 1) & 0x55555555; v = (v & 0x33333333) + ((v >>> 2) & 0x33333333); return (((v + (v >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24; };

/**
 * Runs the check on the card for a power preference. Returns { ok, rows, bits, mismatches, card_ms, cpu_ms } or
 * throws with the reason no check could run. `card_ms` is the best of three submissions, the read back included.
 */
export async function check(power = POWER[0]) {
  const { adapter, reason } = await adapterFor(power);
  if (!adapter) throw new Error(reason);
  const device = await adapter.requestDevice();
  try {
    let seed = 0x9e3779b9;
    const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
    const w = new Uint32Array(ROWS * WORDS).map(rnd), x = new Uint32Array(WORDS).map(rnd);
    const t0 = performance.now();
    const want = new Int32Array(ROWS);
    for (let r = 0; r < ROWS; r++) { let s = 0; for (let i = 0; i < WORDS; i++) s += pop(w[r * WORDS + i] ^ x[i]); want[r] = WORDS * 32 - 2 * s; }
    const cpu_ms = performance.now() - t0;
    const buf = (data, usage) => { const b = device.createBuffer({ size: data.byteLength, usage: usage | GPUBufferUsage.COPY_DST }); device.queue.writeBuffer(b, 0, data); return b; };
    const bw = buf(w, GPUBufferUsage.STORAGE), bx = buf(x, GPUBufferUsage.STORAGE);
    const bo = device.createBuffer({ size: ROWS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
    const br = device.createBuffer({ size: ROWS * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    device.pushErrorScope("validation");
    const pipeline = await device.createComputePipelineAsync({ layout: "auto", compute: { module: device.createShaderModule({ code: SHADER }), entryPoint: "main" } });
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [bw, bx, bo].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    let card_ms = Infinity, got = null;
    for (let round = 0; round < 3; round++) {
      const t = performance.now();
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(ROWS / 64); pass.end();
      enc.copyBufferToBuffer(bo, 0, br, 0, ROWS * 4);
      device.queue.submit([enc.finish()]);
      await br.mapAsync(GPUMapMode.READ);
      got = new Int32Array(br.getMappedRange().slice(0)); br.unmap();
      card_ms = Math.min(card_ms, performance.now() - t);
    }
    const err = await device.popErrorScope();
    if (err) throw new Error("the card refused the shader: " + err.message);
    let mismatches = 0;
    for (let r = 0; r < ROWS; r++) if (got[r] !== want[r]) mismatches++;
    return { ok: mismatches === 0, rows: ROWS, bits: WORDS * 32, mismatches, card_ms, cpu_ms };
  } finally { device.destroy(); }
}
