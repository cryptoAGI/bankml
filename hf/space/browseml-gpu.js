// SPDX-License-Identifier: MIT OR Apache-2.0
// browseML and the graphics card of the device it runs on. What it does: reads the card the browser offers (WebGPU's
// adapter for a power preference, and WebGL's name for it), says what the card could hold, and on request checks it.
// The check, where the browser offers a WebGPU adapter: bankML's own 1-bit kernel (browseml-q1.js) runs on the card
// and every row is compared with the CPU kernel's recorded bits (browseml-q1-vectors.bin, written by bankML's Rust
// test q1_0_vectors_for_webgpu and pinned here by sha256). That is the oracle a card must pass before it may ever
// give a token.
// The check, where there is no adapter: an integer sum (sign bits, xor, population count) as a WebGL 2 fragment
// shader, compared with the processor's. It shows the card computes correctly; it is not bankML's kernel.
// What this module does NOT do: compute an answer. browseML's engine is WebAssembly on the CPU.
// Everything is read in this browser and stays in it.
import * as q1 from "./browseml-q1.js";

/** The CPU kernel's cases for the on-card oracle: three short ones from the oracle's own stream. */
export const VECTORS = { file: "browseml-q1-vectors.bin", bytes: 537520, sha256: "4496c0398dfbee5434b58741ef6553f5216654dbe000b7774b44fde467c9f18e" };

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

// ── the check without WebGPU ────────────────────────────────────────────────────────────────────────────────────────────────
// rows of 2048 sign bits against one vector of 2048 sign bits: out[r] = 2048 − 2·popcount(w[r] xor x), the dot product
// of two ±1 vectors. Integers only: every card must give the processor's result, bit for bit.
const WORDS = 64, ROWS = 4096;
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

// bankML's 1-bit kernel on the card against the CPU kernel's recorded products (browseml-q1.js verify)
async function checkKernel(adapter) {
  const r = await fetch(VECTORS.file);
  if (!r.ok) throw new Error(`the CPU kernel's cases (${VECTORS.file}) could not be fetched: HTTP ${r.status}`);
  const bytes = await r.arrayBuffer();
  const sha = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
  if (sha !== VECTORS.sha256) throw new Error(`the CPU kernel's cases are not the pinned file (sha256 ${sha.slice(0, 12)}…): nothing was run`);
  const cases = q1.parseVectors(bytes);
  const device = await adapter.requestDevice();
  try {
    const v = await q1.verify(device, cases);
    return { ok: v.ok, via: "WebGPU", kernel: true, rows: v.rows, mismatches: v.differing, cases: cases.length, lines: v.lines, first: v.first,
             card_ms: v.lines.reduce((t, l) => t + (+(/\(([\d.]+) ms\)/.exec(l) || [0, 0])[1]), 0) };
  } finally { device.destroy(); }
}

/**
 * Checks the card for a power preference. With a WebGPU adapter: bankML's 1-bit kernel against the CPU kernel's bits,
 * { ok, via: "WebGPU", kernel: true, rows, mismatches, cases, lines, first, card_ms }. Without one: the integer sum
 * through WebGL 2, { ok, via: "WebGL 2", kernel: false, rows, bits, mismatches, card_ms, cpu_ms }.
 * Throws with the reason when no check could run.
 */
export async function check(power = POWER[0]) {
  const { adapter } = await adapterFor(power);
  if (adapter) return checkKernel(adapter);
  let seed = 0x9e3779b9;
  const rnd = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return seed >>> 0; };
  const w = new Uint32Array(ROWS * WORDS).map(rnd), x = new Uint32Array(WORDS).map(rnd);
  const t0 = performance.now();
  const want = new Int32Array(ROWS);
  for (let r = 0; r < ROWS; r++) { let s = 0; for (let i = 0; i < WORDS; i++) s += pop(w[r * WORDS + i] ^ x[i]); want[r] = WORDS * 32 - 2 * s; }
  const cpu_ms = performance.now() - t0;
  const { got, card_ms } = checkWebGL(w, x);
  let mismatches = 0;
  for (let r = 0; r < ROWS; r++) if (got[r] !== want[r]) mismatches++;
  return { ok: mismatches === 0, via: "WebGL 2", kernel: false, rows: ROWS, bits: WORDS * 32, mismatches, card_ms, cpu_ms };
}

/** One line for a check's result, the same wherever it is shown. */
export function checkLine(r) {
  if (!r) return "not run";
  if (r.error) return `could not run: ${r.error}`;
  return r.kernel
    ? `${r.ok ? "✓" : "✗"} bankML's 1-bit kernel through WebGPU: ${r.rows - r.mismatches} of ${r.rows} rows have the CPU kernel's bits (${r.cases} cases, ${r.card_ms.toFixed(1)} ms on the card)${r.ok ? "" : ` — first: row ${r.first.row} of ${r.first.case}, card ${r.first.card_bits}, CPU ${r.first.cpu_bits}`}`
    : `${r.ok ? "✓" : "✗"} an integer sum through WebGL 2 (not bankML's kernel: this browser offers no WebGPU): ${r.rows - r.mismatches} of ${r.rows} rows the same as the processor's · card ${r.card_ms.toFixed(1)} ms, processor ${r.cpu_ms.toFixed(1)} ms`;
}
