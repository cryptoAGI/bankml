// SPDX-License-Identifier: MIT OR Apache-2.0
// browseML and the graphics card of the device it runs on. What it does: reads the card the browser offers (WebGPU's
// adapter for a power preference, and WebGL's name for it), says what the card could hold, and on request checks it.
// The check: bankML's own 1-bit kernel (browseml-q1.js) runs on the card and every row is compared with the CPU
// kernel's recorded bits (browseml-q1-vectors.bin, written by bankML's Rust test q1_0_vectors_for_webgpu and pinned
// here by sha256). Through WebGPU where the browser offers an adapter, through WebGL 2 where it does not: the same
// kernel, the same cases, the same comparison. It is the test a card must pass before it may ever give a token.
// What this module does NOT do: compute an answer. browseML's engine is WebAssembly on the CPU, and gives a card a
// share of its rows only through its own WebGPU backend (browseml-gpu-host.js), after its own test of that card.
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
    const name = n.replace(/^ANGLE \((.*)\)$/, "$1").trim();
    return name && !isBrowserName(name) ? name : null;
  } catch { return null; }
}

/** A browser that hides the card (Brave's fingerprinting protection, Firefox's) answers with its own name, or a
 *  generic one, where the card's would be. That is not a card's name, and is never shown as one. */
export function isBrowserName(n) {
  return /^(brave|chrome|chromium|google chrome|microsoft edge|edge|firefox|mozilla|safari|opera|vivaldi|webkit|webkit webgl|generic renderer|unknown)$/i.test(String(n || "").trim());
}

async function adapterFor(power) {
  if (!navigator.gpu) return { adapter: null, reason: "this browser does not have it" };
  try {
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: POWER.includes(power) ? power : POWER[0] });
    return adapter ? { adapter, reason: null } : { adapter: null, reason: "this browser does not offer it for this card" };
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
  if (bits && !isBrowserName(bits)) return bits;
  return d.webgl || (d.webgpu || d.webgl2 ? "not named: this browser hides the card's name" : "none reported");
}

// ── the check ──────────────────────────────────────────────────────────────────────────────────────────────────────
// the CPU kernel's cases, refused unless they are the pinned file
async function cases() {
  const r = await fetch(VECTORS.file);
  if (!r.ok) throw new Error(`the test's data (${VECTORS.file}) could not be fetched: HTTP ${r.status}`);
  const bytes = await r.arrayBuffer();
  const sha = [...new Uint8Array(await crypto.subtle.digest("SHA-256", bytes))].map((b) => b.toString(16).padStart(2, "0")).join("");
  if (sha !== VECTORS.sha256) throw new Error(`the test's data is not the pinned file (sha256 ${sha.slice(0, 12)}…): nothing was run`);
  return q1.parseVectors(bytes);
}

/**
 * Checks the card for a power preference: bankML's 1-bit kernel on it against the CPU kernel's bits. Through WebGPU
 * where there is an adapter, else through WebGL 2 (also if WebGPU fails to run it at all; `note` then says why).
 * Returns { ok, via: "WebGPU" | "WebGL 2", rows, mismatches, cases, lines, first, card_ms, note }.
 * Throws with the reason when the kernel could not run either way.
 */
export async function check(power = POWER[0]) {
  const c = await cases();
  const shape = (v, via, note) => ({ ok: v.ok, via, rows: v.rows, mismatches: v.differing, cases: c.length, lines: v.lines, first: v.first, card_ms: v.ms, note: note || null });
  const { adapter } = await adapterFor(power);
  let note = null;
  if (adapter) {
    let device = null;
    try { device = await adapter.requestDevice(); return shape(await q1.verify(device, c), "WebGPU"); }
    catch (e) { note = "WebGPU could not run it: " + (e.message || e); }
    finally { if (device) device.destroy(); }
  }
  if (!hasWebGL2()) throw new Error(note || "this browser offers neither WebGPU nor WebGL 2, so nothing can run on the card");
  return shape(await q1.verifyGL(c), "WebGL 2", note);
}

/** One line for a check's result, the same wherever it is shown. */
export function checkLine(r) {
  if (!r) return "not run yet";
  if (r.error) return `could not run: ${r.error}`;
  const how = `through ${r.via}${r.note ? ` (${r.note})` : ""}`;
  return r.ok
    ? `✓ passed. bankML's 1-bit kernel ran on this card ${how}: all ${r.rows} results match the CPU's, bit for bit`
    : `✗ failed. bankML's 1-bit kernel ran on this card ${how}: ${r.mismatches} of ${r.rows} results differ from the CPU's (first: row ${r.first.row} of ${r.first.case}, card ${r.first.card_bits}, CPU ${r.first.cpu_bits})`;
}
