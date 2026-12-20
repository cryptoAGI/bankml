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

// `power` undefined: no options at all, which is how a card is DETECTED. powerPreference is a hint for choosing between
// two cards and must not decide whether an adapter is returned (WebGPU, adapter selection): it is passed only when a
// card is USED (the test, the engine), never to find out whether there is one. Reference: docs/webgpu.md.
async function adapterFor(power) {
  if (!navigator.gpu) return { adapter: null, reason: "this browser does not have it" };
  try {
    const adapter = await (POWER.includes(power) ? navigator.gpu.requestAdapter({ powerPreference: power }) : navigator.gpu.requestAdapter());
    return adapter ? { adapter, reason: null } : { adapter: null, reason: "this browser does not offer it for this card" };
  } catch (e) { return { adapter: null, reason: "the browser refused an adapter: " + (e.message || e) }; }
}

/**
 * What the browser says of the card. No setting takes part: the adapter is asked for with no options, and WebGL is
 * read as it is. `modelBytes`: the size the model's weights would need in one buffer, to say whether the card's limits
 * would hold them.
 */
export async function detect(modelBytes = 0) {
  const power = undefined;
  const out = { webgl: webglName(), webgl2: hasWebGL2(), webgpu: false, reason: null, adapter: null, f16: false, limits: null, holdsModel: null, software: null };
  const { adapter, reason } = await adapterFor(power);
  if (!adapter) { out.reason = reason; return out; }
  out.webgpu = true;
  let info = adapter.info || null;
  if (!info && adapter.requestAdapterInfo) { try { info = await adapter.requestAdapterInfo(); } catch { /* kept back */ } }
  out.adapter = { vendor: (info && info.vendor) || "", architecture: (info && info.architecture) || "", device: (info && info.device) || "", description: (info && info.description) || "" };
  out.software = !!((info && info.isFallbackAdapter) || adapter.isFallbackAdapter);  // on the info now; the adapter's own is the removed form
  out.f16 = adapter.features.has("shader-f16");
  const L = adapter.limits;
  out.limits = { maxBufferSize: L.maxBufferSize, maxStorageBufferBindingSize: L.maxStorageBufferBindingSize, maxComputeInvocationsPerWorkgroup: L.maxComputeInvocationsPerWorkgroup };
  if (modelBytes) out.holdsModel = L.maxBufferSize >= modelBytes && L.maxStorageBufferBindingSize >= modelBytes;
  return out;
}

/**
 * The card recognised from the browser's own words (WebGPU's adapter info, WebGL's renderer string): its vendor, its
 * model, and whether it is integrated, discrete or a software renderer. Where the browser hides the card, everything
 * is "unknown": never a guess. (The rules are those of ultimate-bankml-ui's recogniseGpu.)
 * Returns { vendor, model, kind }: vendor "NVIDIA" | "AMD" | "Intel" | "Apple" | "Qualcomm" | "ARM" | "software" |
 * "unknown"; model a string or null; kind "integrated" | "discrete" | "software" | "unknown".
 */
export function recognise(d) {
  const a = (d && d.adapter) || {}, renderer = (d && d.webgl) || a.description || "";
  const text = [a.vendor, a.architecture, a.device, a.description, d && d.webgl].filter((x) => x && !isBrowserName(x)).join(" ");
  // ANGLE's "Vendor, Model (0x…) Direct3D11 …, D3D11" and Mesa's "Model (driver detail), OpenGL …": the first part
  // that names a card, not only its vendor or the graphics API
  // "Vulkan 1.4.318 (AMD Radeon Vega 3 Graphics (RADV RAVEN2) (0x000015D8))": the card is inside the API's brackets;
  // "ANGLE Metal Renderer: Apple M2": after the colon
  const parts = renderer.split(/,\s*/).map((x) => { const inner = /^(?:vulkan|opengl|direct3d|metal)[^(]*\((.*)\)\s*$/i.exec(x.trim()); return (inner ? inner[1] : x).replace(/^ANGLE Metal Renderer:\s*/i, ""); });
  const seg = parts.find((x) => /radeon|geforce|rtx|gtx|quadro|tesla|intel|arc|iris|uhd|apple|adreno|mali|vega|nvidia|amd|m[1-4]\b/i.test(x)
    && !/^(amd|nvidia|intel|google|apple|qualcomm|arm|ati)( inc\.?| corporation)?$/i.test(x.trim()) && !/^(vulkan|opengl|direct3d|d3d|metal)/i.test(x.trim())) || "";
  const model = seg.replace(/\(0x[0-9a-f]+\)/gi, "").replace(/\b(Direct3D\d*|vs_\d_\d|ps_\d_\d|D3D\d*)\b/gi, "").replace(/\(([^()]*)\)/g, "")
    .replace(/\(TM\)|\(R\)|®|™/g, "").replace(/\b(AMD|NVIDIA|Intel|Corporation|Inc\.?)\b/gi, "").replace(/[()]/g, "").replace(/\s+/g, " ").trim() || null;
  const t = text.toLowerCase(), m = (model || "").toLowerCase();
  if ((d && d.software) || /swiftshader|llvmpipe|softpipe|lavapipe|microsoft basic render|software rasterizer/.test(t)) return { vendor: "software", model, kind: "software" };
  const vendor = /nvidia|geforce|quadro|tesla|rtx|gtx/.test(t) ? "NVIDIA" : /\bamd\b|radeon|\bati\b/.test(t) ? "AMD" : /intel/.test(t) ? "Intel"
    : /apple/.test(t) ? "Apple" : /qualcomm|adreno/.test(t) ? "Qualcomm" : /\barm\b|mali/.test(t) ? "ARM" : "unknown";
  const kind = vendor === "NVIDIA" ? (/tegra/.test(t) ? "integrated" : "discrete")
    : vendor === "AMD" ? (/\b(rx|pro|w\d{4}|instinct|fury|nano)\b|rx ?\d{3,4}|\b(r9|r7)\b/.test(m) ? "discrete"
        : /vega \d+\b|radeon graphics|\d{3}m\b|raven|renoir|cezanne|rembrandt|phoenix|barcelo|lucienne|picasso|apu|gcn-5/.test(t) ? "integrated" : "unknown")
    : vendor === "Intel" ? (/\barc\b/.test(m) && !/arc graphics$/.test(m) ? "discrete" : "integrated")
    : vendor === "Apple" || vendor === "Qualcomm" || vendor === "ARM" ? "integrated" : "unknown";
  return { vendor, model, kind };
}

/** One line for the card: its name as far as the browser gives it. */
export function nameOf(d) {
  if (!d) return "not read";
  const a = d.adapter, bits = a ? [a.vendor, a.architecture, a.device || a.description].filter(Boolean).join(" ") : "";
  const k = recognise(d);
  if (k.model) return k.vendor !== "unknown" && !k.model.toLowerCase().includes(k.vendor.toLowerCase()) ? `${k.vendor} ${k.model}` : k.model;
  if (bits && !isBrowserName(bits)) return bits;
  if (d.webgl) return d.webgl;
  const who = typeof navigator !== "undefined" && navigator.brave ? "Brave" : "this browser";
  return d.webgpu || d.webgl2 ? `not named: ${who} hides the card's name from web pages` : "none reported";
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
 * Returns { ok, via: "WebGPU" | "WebGL 2", rows, mismatches, cases, lines, first, card_ms, timing, note }; `timing`
 * is browseml-q1.js compare's: per case the first, best and median time of one product, and the rows and weights a second.
 * Throws with the reason when the kernel could not run either way.
 */
export const REPEATS = 5;   // each case again this many times, for the timing; every run's bits are checked
export async function check(power = POWER[0]) {
  const c = await cases();
  const shape = (v, via, note) => ({ ok: v.ok, via, rows: v.rows, mismatches: v.differing, cases: c.length, lines: v.lines, first: v.first, card_ms: v.ms, timing: v.timing, note: note || null });
  const { adapter } = await adapterFor(power);
  let note = null;
  if (adapter) {
    let device = null;
    try { device = await adapter.requestDevice(); return shape(await q1.verify(device, c, REPEATS), "WebGPU"); }
    catch (e) { note = "WebGPU could not run it: " + (e.message || e); }
    finally { if (device) device.destroy(); }
  }
  if (!hasWebGL2()) throw new Error(note || "this browser offers neither WebGPU nor WebGL 2, so nothing can run on the card");
  return shape(await q1.verifyGL(c, null, REPEATS), "WebGL 2", note);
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
