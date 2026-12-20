// SPDX-License-Identifier: MIT OR Apache-2.0
// browseML and the graphics card of the device it runs on. What it does: reads the card the browser offers (WebGPU's
// adapter for a power preference, and WebGL's name for it), says what the card could hold, and on request runs a
// check on it: one shader whose every result is compared with the processor's. The check runs through WebGPU where
// the browser offers an adapter and through WebGL 2 where it does not, so it can run in nearly every browser.
// What it does NOT do: compute an answer. browseML's engine is WebAssembly on the CPU; no token comes from the card.
// The check is integer arithmetic (sign bits, xor, population count), so "the same" is exact on any card. It shows
// that compute shaders run correctly here, the condition for a 1-bit kernel on the card. It is not bankML's kernel,
// whose sums are in floating point and need their own oracle before any card may give a token.
// Everything is read in this browser and stays in it.

export const POWER = ["high-performance", "low-power"];

/** Whether the browser gives a WebGL 2 context: what the check falls back to without WebGPU. */
export function hasWebGL2() { try { return !!document.createElement("canvas").getContext("webgl2"); } catch { return false; } }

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
  const out = { power, webgl: webglName(), webgl2: hasWebGL2(), webgpu: false, reason: null, adapter: null, f16: false, limits: null, holdsModel: null, software: null };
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

// the same sum as a WebGL 2 fragment shader: one pixel a row, integer textures in, an integer target out
const GL_VERT = `#version 300 es
void main() { vec2 p = vec2(float((gl_VertexID << 1) & 2), float(gl_VertexID & 2)); gl_Position = vec4(p * 2.0 - 1.0, 0.0, 1.0); }`;
const GL_FRAG = `#version 300 es
precision highp float; precision highp int; precision highp usampler2D;
uniform usampler2D W; uniform usampler2D X; out int o;
uint pop(uint v) { v = v - ((v >> 1) & 0x55555555u); v = (v & 0x33333333u) + ((v >> 2) & 0x33333333u); return (((v + (v >> 4)) & 0x0F0F0F0Fu) * 0x01010101u) >> 24; }
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); int r = p.y * 64 + p.x; uint s = 0u;
  for (int i = 0; i < ${WORDS}; i++) { int k = r * ${WORDS} + i; s += pop(texelFetch(W, ivec2(k & 511, k >> 9), 0).r ^ texelFetch(X, ivec2(i, 0), 0).r); }
  o = ${WORDS * 32} - 2 * int(s);
}`;
function checkWebGL(w, x) {
  const gl = document.createElement("canvas").getContext("webgl2");
  if (!gl) throw new Error("this browser gives neither a WebGPU adapter nor WebGL 2");
  try {
    const sh = (type, src) => { const o = gl.createShader(type); gl.shaderSource(o, src); gl.compileShader(o); if (!gl.getShaderParameter(o, gl.COMPILE_STATUS)) throw new Error("the card refused the shader: " + gl.getShaderInfoLog(o)); return o; };
    const prog = gl.createProgram(); gl.attachShader(prog, sh(gl.VERTEX_SHADER, GL_VERT)); gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, GL_FRAG)); gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error("the card refused the program: " + gl.getProgramInfoLog(prog));
    const tex = (unit, internal, width, height, format, type, data) => {
      const t = gl.createTexture(); gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t);
      gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST); gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
      gl.texImage2D(gl.TEXTURE_2D, 0, internal, width, height, 0, format, type, data); return t;
    };
    tex(0, gl.R32UI, 512, 512, gl.RED_INTEGER, gl.UNSIGNED_INT, w);      // 4096 rows × 64 words, 512 a line
    tex(1, gl.R32UI, WORDS, 1, gl.RED_INTEGER, gl.UNSIGNED_INT, x);
    const target = tex(2, gl.R32I, 64, 64, gl.RED_INTEGER, gl.INT, null);  // one pixel a row
    const fb = gl.createFramebuffer(); gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, target, 0);
    if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) throw new Error("the card gives no integer target to draw into");
    gl.useProgram(prog); gl.uniform1i(gl.getUniformLocation(prog, "W"), 0); gl.uniform1i(gl.getUniformLocation(prog, "X"), 1);
    gl.viewport(0, 0, 64, 64);
    const px = new Int32Array(ROWS * 4);
    let card_ms = Infinity;
    for (let round = 0; round < 3; round++) {
      const t = performance.now();
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.readPixels(0, 0, 64, 64, gl.RGBA_INTEGER, gl.INT, px);
      card_ms = Math.min(card_ms, performance.now() - t);
    }
    const e = gl.getError(); if (e) throw new Error("WebGL error " + e);
    const got = new Int32Array(ROWS); for (let r = 0; r < ROWS; r++) got[r] = px[r * 4];
    return { got, card_ms };
  } finally { const lose = gl.getExtension("WEBGL_lose_context"); if (lose) lose.loseContext(); }
}

async function checkWebGPU(adapter, w, x) {
  const device = await adapter.requestDevice();
  try {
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
    return { got, card_ms };
  } finally { device.destroy(); }
}

/**
 * Runs the check for a power preference: through WebGPU where the browser offers an adapter, else through WebGL 2.
 * Returns { ok, via, rows, bits, mismatches, card_ms, cpu_ms } or throws with the reason no check could run.
 * `card_ms` is the best of three runs, the read back included.
 */
export async function check(power = POWER[0]) {
  let seed = 0x9e3779b9;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
  const w = new Uint32Array(ROWS * WORDS).map(rnd), x = new Uint32Array(WORDS).map(rnd);
  const t0 = performance.now();
  const want = new Int32Array(ROWS);
  for (let r = 0; r < ROWS; r++) { let s = 0; for (let i = 0; i < WORDS; i++) s += pop(w[r * WORDS + i] ^ x[i]); want[r] = WORDS * 32 - 2 * s; }
  const cpu_ms = performance.now() - t0;
  const { adapter } = await adapterFor(power);
  const { got, card_ms } = adapter ? await checkWebGPU(adapter, w, x) : checkWebGL(w, x);
  let mismatches = 0;
  for (let r = 0; r < ROWS; r++) if (got[r] !== want[r]) mismatches++;
  return { ok: mismatches === 0, via: adapter ? "WebGPU" : "WebGL 2", rows: ROWS, bits: WORDS * 32, mismatches, card_ms, cpu_ms };
}
