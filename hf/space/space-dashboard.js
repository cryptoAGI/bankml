// SPDX-License-Identifier: MIT OR Apache-2.0
// The page behind the input field: this computer's controls and diagnostics. What the visitor's own machine gives
// bankML (threads, memory for the context, the length of an answer), what it measured
// (each answer's prompt and generation speed, time to first token, the engine's memory, the browser's storage),
// and what to change, worked out from those measurements. The same report is T mode's `diag` (window.bankmlDiag).
// Reads window.bankmlStats and window.bankmlSettings (bankml-chat.js); everything stays in this browser.
// The disk and cache controls (browseml-fetch.js): what browseML keeps here and its size, persistent storage and the
// request to keep it, "remove the model after this session", and "clear browseML's cache" (confirmed in the page).
import * as browseml from "./browseml.js";
import * as fetcher from "./browseml-fetch.js";

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter((k) => k !== null && k !== undefined)); return e; };
const cores = navigator.hardwareConcurrency || 1;
const isolated = !!(globalThis.crossOriginIsolated && typeof SharedArrayBuffer !== "undefined");
const MB = (b) => (b ? (b < 1e6 ? `${(b / 1e3).toFixed(1)} KB` : `${(b / 1e6).toFixed(0)} MB`) : "—");
const fmt = (x, d = 1, unit = "") => (x === null || x === undefined || Number.isNaN(x) ? "—" : `${Number(x).toFixed(d)}${unit}`);
// Bonsai-1.7B's KV cache in f16: 28 layers × (8 heads × 128) × K and V × 2 bytes, per token of context
const KV_BYTES_PER_TOKEN = 28 * 1024 * 2 * 2;
const CTX = [1024, 2048, 4096];
// the context advised where the device reports little memory: the same rule as the browseML card (caps.ctxCapFor)
const lowCap = () => { const m = navigator.deviceMemory; return typeof m !== "number" ? null : m <= 2 ? 1024 : m <= 4 ? 2048 : null; };
// a token is about 3.6 characters of English for this tokenizer: an estimate, said as one
const tokensOf = (chars) => Math.round(chars / 3.6);

let storage = null, kept = [], persistedNow = null, confirmClear = false, checking = false;
async function refreshStorage() {
  try { storage = navigator.storage && navigator.storage.estimate ? await navigator.storage.estimate() : null; } catch { storage = null; }
  try { storage = { ...(storage || {}), model: await browseml.cachedBytes() }; } catch {}
  try { kept = await fetcher.keptFiles(); } catch { kept = []; }
  persistedNow = await fetcher.persisted();
}
// the persona of whoever speaks now (bankML or Savante), in tokens: an estimate
const promptSize = () => { const p = window.bankmlStats && window.bankmlStats.prompt; return p ? { who: p.speaker, tokens: tokensOf(p.chars) } : { who: "the persona", tokens: 0 }; };
// the threads the engine can take here: every core up to browseML's cap when isolated, else one
const maxThreads = () => browseml.threads();

// ── your own bankML, as it measures itself: /bankml/usage (now) and /bankml/metrics (its answers), read from the serve the
// visitor connected, only while that tab is chosen. What it cannot read is null there, and "not measured" here.
let own = null, ownBusy = false;
const num = (x) => (typeof x === "number" && Number.isFinite(x) ? x : null);
const measured = (x, d, unit) => (num(x) === null ? "not measured" : `${x.toFixed(d)}${unit}`);
async function refreshOwn() {
  const l = window.bankmlStats && window.bankmlStats.local;
  if (!l || (window.bankmlStats.mode || "browse") !== "local") { own = null; return; }
  if (ownBusy) return;
  ownBusy = true;
  const read = (p) => fetch(l.endpoint + p, { cache: "no-store" }).then((r) => (r.ok ? r.json() : null), () => null);
  try {
    const [usage, metrics] = await Promise.all([read("/bankml/usage"), read("/bankml/metrics")]);
    own = { usage, metrics, at: Date.now() };
  } finally { ownBusy = false; }
}
/** The rows of the card and of T mode's diag: [what, value, class]. */
function ownRows() {
  if (!own || (!own.usage && !own.metrics)) return null;
  const u = own.usage || {}, m = own.metrics || {}, recs = Array.isArray(m.records) ? m.records : [], a = recs[recs.length - 1] || {};
  const gpus = Array.isArray(u.gpus) ? u.gpus : [];
  return {
    energy: [
      ["reading, last answer", measured(a.joules_per_prompt_token, 2, " J per token")],
      ["writing, last answer", measured(a.joules_per_eval_token, 2, " J per token")],
      ["the whole last answer", num(a.energy_j) === null ? "not measured" : `${measured(a.energy_j, 1, " J")} (${measured(a.prompt_j, 1, "")} reading + ${measured(a.eval_j, 1, "")} writing)`],
      [`all it remembers (${num(m.kept) ?? 0})`, measured(m.energy_j, 0, " J")],
      ["processor now", measured(u.package_watts, 1, " W")],
      ["its cores now", measured(u.core_watts, 1, " W")],
      ["whole computer, on battery", measured(u.battery_watts, 1, " W")],
    ],
    engine: [
      ["reading", measured(a.prompt_tps, 1, " tok/s")],
      ["writing", measured(a.eval_tps, 1, " tok/s")],
      ["processor use", measured(u.cpu_percent, 0, " % of one core")],
      ["memory it holds", num(u.rss_bytes) === null ? "not measured" : MB(u.rss_bytes)],
      ["memory still free", num(u.mem_available_bytes) === null ? "not measured" : MB(u.mem_available_bytes)],
      ["graphics card", gpus.length ? gpus.map((g) => g.driver || "card").join("; ") : "none reported"],
      // counted in the engine since 0.4.8; an older bankML does not send the fields at all
      ["its part of the last answer", !("gpu_share" in a) ? (recs.length ? "not reported (bankML 0.4.8 or newer reports it)" : "not measured") : num(a.gpu_share) === null ? "none: the processor computed it" : `${(100 * a.gpu_share).toFixed(1)} % of the writing`],
      ["1-bit kernel, last answer", a.kernel === "lookup" ? "table lookup (the fast one)" : a.kernel === "rows" ? "row by row (no room for the fast one, or turned off)" : "not reported"],
    ],
    measuresEnergy: num(u.package_watts) !== null || num(m.energy_j) !== null,
  };
}

/** What the measurements say to change: each line is a finding and what to do about it. */
function advice(S, st) {
  const out = [], last = st.answers.filter((a) => a.mode === "browse").slice(-1)[0], persona = promptSize();
  const mode = st.mode || "browse";
  if (mode === "browse") {
    if (!isolated) out.push(["warn", "One thread: this page is not cross-origin isolated (or this browser has no SharedArrayBuffer). Open the Space directly — pythai-bankml.static.hf.space — in Chrome, Edge or Firefox to use every core."]);
    else if (st.browse && st.browse.threads < maxThreads()) out.push(["ok", `${st.browse.threads} of ${maxThreads()} threads in use${cores > maxThreads() ? ` (bankML in this browser takes at most ${browseml.MAX_THREADS} of the ${cores} cores)` : ""}. More threads answer faster; fewer leave the computer free for other work.`]);
    if (!st.browse) out.push(["warn", `browseML is not loaded: Load downloads ${MB(browseml.MODEL.bytes)} once, then it starts in seconds from this browser's cache.`]);
    if (last && last.prompt_tps) {
      const next = persona.tokens + 40;
      out.push(["ok", `Reading speed ${fmt(last.prompt_tps, 1)} tokens/s: a new conversation's first answer reads about ${next} tokens of ${persona.who}'s persona first — about ${fmt(next / last.prompt_tps, 0)} s. Later answers in the same window read only what is new (${last.cache_n ?? 0} tokens were reused last time).`]);
    }
    const more = isolated && st.browse && st.browse.threads < maxThreads();
    if (last && last.gen_tps && last.gen_tps < 1) out.push(["warn", `Writing at ${fmt(last.gen_tps, 2)} tokens/s: close other busy tabs, ${more ? "raise the threads, " : ""}or shorten answers (now ${S.maxTokens} tokens at most).`]);
    const kv = S.ctx * KV_BYTES_PER_TOKEN, dev = navigator.deviceMemory ? navigator.deviceMemory * 1e9 : null;
    if (dev && browseml.MODEL.bytes + kv > dev * 0.5) out.push(["warn", `Context ${S.ctx} reserves ${MB(kv)} for its cache, beside the ${MB(browseml.MODEL.bytes)} model, on a device that reports about ${navigator.deviceMemory} GB: a smaller context leaves more for the rest.`]);
    if (storage && storage.quota && storage.usage / storage.quota > 0.8) out.push(["warn", `This site's storage is ${fmt(100 * storage.usage / storage.quota, 0)} % full: the browser may evict the cached model.`]);
  }
  if (mode === "local" && !(st.local && st.local.verified && st.local.verified.guard === "play")) out.push(["warn", "Your own bankML is not connected: start it with ./install.sh start --space, then connect."]);
  if (!out.length) out.push(["ok", "Nothing to change: the measurements look healthy."]);
  return out;
}

function sparkline(values) {
  const w = 220, h = 40, max = Math.max(1e-9, ...values);
  const pts = values.map((v, i) => `${values.length === 1 ? w / 2 : (i * w) / (values.length - 1)},${h - 2 - (v / max) * (h - 6)}`).join(" ");
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", `0 0 ${w} ${h}`); svg.setAttribute("class", "spark"); svg.setAttribute("role", "img");
  svg.setAttribute("aria-label", `generation speed of the last ${values.length} answers, at most ${max.toFixed(2)} tokens per second`);
  if (values.length) { const pl = document.createElementNS(svg.namespaceURI, "polyline"); pl.setAttribute("points", pts); svg.append(pl); }
  return svg;
}

function card(title, ...body) { return el("div", { className: "dcard" }, el("h3", { textContent: title }), ...body); }
function kv(rows) {
  const dl = el("dl", { className: "dkv" });
  for (const [k, v, cls] of rows) dl.append(el("dt", { textContent: k }), el("dd", { textContent: v, className: cls || "" }));
  return dl;
}

// what the card test measured, as a table and three plain lines: the time of one product (the data sent to the card,
// the kernel run, the result read back), a rate, that rate against one token's products, and what is not measured
function cardMeasured(gc) {
  const t = gc.timing, ms = (x) => (x < 10 ? x.toFixed(2) : x.toFixed(1)), n = (x) => Math.round(x).toLocaleString("en-US");
  const M = browseml.MODEL, perToken = t.weights_per_s ? M.q1Weights / t.weights_per_s : null;
  return el("div", { className: "dmeasure" },
    el("table", {},
      el("thead", {}, el("tr", {}, ...["case (rows × weights)", "bit-exact", "first", "best", "median", "rows / s"].map((h) => el("th", { textContent: h })))),
      el("tbody", {}, ...t.cases.map((c) => el("tr", {}, ...[c.shape, `${c.rows} of ${c.rows}`, `${ms(c.first_ms)} ms`, `${ms(c.best_ms)} ms`, `${ms(c.median_ms)} ms`, n(c.rows / (c.median_ms / 1000))].map((v) => el("td", { textContent: v })))))),
    el("p", { textContent: `Measured: ${n(t.rows)} rows (${(t.weights / 1e6).toFixed(1)} million 1-bit weights) in ${ms(t.median_ms)} ms at the median of ${t.repeats} runs, ${ms(t.best_ms)} ms at best: ${n(t.rows_per_s)} rows, ${(t.weights_per_s / 1e6).toFixed(0)} million weights a second. Each time is one product: the data sent to the card, the kernel run, the result read back.` }),
    el("p", { textContent: perToken ? `Against a token: one token of ${M.title} is ${n(M.q1Rows)} such rows (${n(M.q1Weights / 1e6)} million weights). At the test's rate those products would take ${perToken < 10 ? perToken.toFixed(2) : perToken.toFixed(1)} s a token (${(1 / perToken).toFixed(2)} tokens a second). That is the test carried over, not an answer: no token was computed here, and the test sends the weights with every product, which an engine does once. Tokens are counted per answer, under Usage.` : "" }),
    el("p", { textContent: "Power: not measured here. A browser gives a page no energy counter, so no joules are shown rather than a guess. On our test machine (Radeon Vega 3) this test drew 2.6 to 4.0 W against 1.6 to 2.3 W idle, read at the processor's counter. bankML on your own machine measures joules per answer." }));
}

function render() {
  const root = $("dash"); if (!root || !window.bankmlSettings) return;
  // never under the visitor's hand: a slider being dragged or a menu open keeps its element
  if (root.contains(document.activeElement) && /^(INPUT|SELECT)$/.test(document.activeElement.tagName)) return;
  const S = window.bankmlSettings.get(), st = window.bankmlStats, set = window.bankmlSettings.set;
  const b = st.browse, mode = st.mode || "browse";
  const answers = st.answers, last = answers[answers.length - 1];
  // the threads a reload would give: capped as browseml.js caps them, so above 8 cores "reload to apply" does not stay
  const loaded = !!b, pendingThreads = Math.max(1, Math.min(maxThreads(), S.threads || cores)), stale = loaded && (b.threads !== pendingThreads || b.ctx !== S.ctx);

  // who answers, and the engine's state
  const engineRows = mode === "browse"
    ? (b ? [["engine", `bankML ${b.version} in this browser (WebAssembly)`], ["model", `${b.model} · verified`, "ok"], ["sha256", `${b.sha256.slice(0, 16)}…`],
            ["threads", `${b.threads} of ${cores} cores${isolated ? (cores > maxThreads() ? ` (at most ${browseml.MAX_THREADS} here)` : "") : " (not isolated: one)"}`],
            ["build", b.build === "browseml-mt-relaxed.wasm" ? "relaxed SIMD (fused multiply-add) — the fastest" : b.build === "browseml-mt.wasm" ? "SIMD, threads (no relaxed SIMD here)" : "SIMD, one thread"], ["context", `${b.ctx} tokens`], ["engine memory", MB(browseml.memoryBytes)], ["loaded in", fmt(b.load_ms / 1000, 0, " s")]]
         : [["engine", "browseML not loaded"], ["model", `${browseml.MODEL.title}, ${MB(browseml.MODEL.bytes)}`], ["in this browser's cache", storage && storage.model ? "yes" : "no"]])
    : mode === "local"
    ? (st.local ? [["engine", `your bankml serve at ${st.local.endpoint}`], ["model", st.local.verified?.name || "—", st.local.verified?.guard === "play" ? "ok" : "warn"], ["round trip", fmt(st.local.rtt_ms, 0, " ms")]] : [["engine", "your own bankML: not connected"]])
    : [];
  const engineBtns = el("div", { className: "drow" });
  if (mode === "browse") {
    engineBtns.append(
      // never a download from here: a model not yet kept in this browser goes through browseML's consent card
      el("button", { type: "button", textContent: loaded ? (stale ? "Apply: reload the engine" : "Reload the engine") : storage && storage.model ? "Start bankML in this browser" : "Open browseML's card (download and verify)", className: stale || !loaded ? "primary" : "",
        onclick: async (e) => { e.target.disabled = true; try { if (loaded) await window.bankmlReloadBrowse(); else if (storage && storage.model) await window.bankmlLoadBrowse(); else window.bankmlBrowseCard && window.bankmlBrowseCard.show(); } finally { render(); } } }),
      ...(loaded ? [el("button", { type: "button", textContent: "Unload (free its memory)", onclick: () => { try { browseml.unload(); st.browse = null; st.emit(); } catch (err) { alertLine(err.message); } } })] : []));  // append() would write "null"
  }

  // the controls
  const threadOut = el("output", { textContent: `${pendingThreads}` });
  const threads = el("input", { type: "range", min: 1, max: maxThreads(), value: pendingThreads, disabled: !isolated,
    oninput: (e) => { threadOut.textContent = e.target.value; }, onchange: (e) => set({ threads: +e.target.value }) });
  const ctx = el("select", { onchange: (e) => set({ ctx: +e.target.value }) },
    ...CTX.map((c) => el("option", { value: c, selected: S.ctx === c, textContent: `${c} tokens · ${MB(c * KV_BYTES_PER_TOKEN)} of cache · about ${MB(browseml.MODEL.bytes + c * KV_BYTES_PER_TOKEN + 96e6)} in all (estimate)` })));
  const maxOut = el("output", { textContent: `${S.maxTokens}` });
  const maxT = el("input", { type: "range", min: 32, max: 512, step: 32, value: S.maxTokens,
    oninput: (e) => { maxOut.textContent = e.target.value; }, onchange: (e) => set({ maxTokens: +e.target.value }) });
  const controls = card("Controls",
    el("label", { className: "dctl" }, el("span", { textContent: "threads" }), threads, threadOut,
      el("small", { textContent: isolated ? `of ${cores} cores${cores > maxThreads() ? ` (at most ${browseml.MAX_THREADS} here)` : ""} · applies on reload` : "one: this page is not cross-origin isolated" })),
    el("label", { className: "dctl" }, el("span", { textContent: "context" }), ctx, el("small", { textContent: "how much of a conversation it holds · applies on reload" })),
    el("label", { className: "dctl" }, el("span", { textContent: "answer length" }), maxT, maxOut, el("small", { textContent: "tokens at most, from the next answer" })),
    stale ? el("p", { className: "dnote warn", textContent: `The engine runs ${b.threads} thread${b.threads > 1 ? "s" : ""} and context ${b.ctx}: reload it to apply.` }) : null);

  // usage, measured
  const gen = answers.filter((a) => a.gen_tps).map((a) => a.gen_tps).slice(-30);
  const totals = answers.reduce((t, a) => ({ n: t.n + 1, tok: t.tok + (a.predicted_n || 0), ms: t.ms + (a.total_ms || 0) }), { n: 0, tok: 0, ms: 0 });
  const dv = last && last.mode === "browse" ? last.device : null;  // this device's part of the last answer, by the engine's count
  const pct = (x) => (x == null ? "0 %" : `${(100 * x).toFixed(1)} %`);
  const mine = answers.reduce((t, a) => (a.device ? { n: t.n + 1, read: t.read + a.device.read_n, written: t.written + a.device.written_n } : t), { n: 0, read: 0, written: 0 });
  const usage = card("Usage, measured",
    kv(last ? [["last answer", `${last.speaker} via ${{ browse: "browseML", local: "your bankML" }[last.mode]} · ${last.ok ? "✓ receipt" : "✗ receipt"}`, last.ok ? "ok" : "warn"],
               ["first token", fmt(last.ttft_ms / 1000, 1, " s")], ["reading", `${fmt(last.prompt_tps, 1, " tok/s")} · ${last.prompt_n ?? "—"} tokens (${last.cache_n ?? 0} reused)`],
               ["writing", `${fmt(last.gen_tps, 2, " tok/s")} · ${last.predicted_n ?? "—"} tokens`], ["whole answer", fmt(last.total_ms / 1000, 1, " s")],
               ...(dv ? [["this device computed", `${dv.read_n} tokens read${dv.reused_n ? ` (${dv.reused_n} more reused, not computed again)` : ""} + ${dv.written_n} written · the engine's count, ${dv.agrees ? "the same as the receipt's" : "✗ not the receipt's"}`, dv.agrees ? "ok" : "warn"],
                         ["of that, the card", dv.card_read == null && dv.card_write == null ? "none: the CPU computed all of it"
                           : `${pct(dv.card_read)} of the reading and ${pct(dv.card_write)} of the writing (1-bit weight products) · ${fmt(dv.card_ms, 0, " ms")} with work in hand; the CPU the rest`],
                         ["energy", "not measured: a browser has no energy counter (your own bankML measures joules per token)"]] : [])]
             : [["last answer", "none yet: start bankML, then ask"]]),
    el("div", { className: "dspark" }, sparkline(gen), el("small", { textContent: gen.length ? `writing speed, last ${gen.length} answers` : "writing speed appears after an answer" })),
    kv([["this visit", `${totals.n} answer${totals.n === 1 ? "" : "s"} · ${totals.tok} tokens written · ${fmt(totals.ms / 1000, 0, " s")} computing`],
        ...(mine.n ? [["by this device", `${mine.n} answer${mine.n === 1 ? "" : "s"} · ${mine.read} tokens read + ${mine.written} written, counted by the engine · energy not measured`]] : [])]));

  // memory and storage
  const heap = performance.memory ? `${MB(performance.memory.usedJSHeapSize)} of ${MB(performance.memory.jsHeapSizeLimit)}` : "not reported by this browser";
  const mem = card("Memory",
    kv([["engine (WebAssembly)", loaded ? MB(browseml.memoryBytes) : "—"], ["page (JavaScript heap)", heap],
        ["this device", navigator.deviceMemory ? `about ${navigator.deviceMemory} GB (rounded by the browser)` : "not reported"],
        ["context cache", `${MB(S.ctx * KV_BYTES_PER_TOKEN)} at ${S.ctx} tokens (estimate)`],
        ["browseML needs", `about ${MB(browseml.MODEL.bytes + S.ctx * KV_BYTES_PER_TOKEN + 96e6)}: the model, the context cache and the engine's scratch (estimate)`]]),
    lowCap() && S.ctx > lowCap() ? el("p", { className: "dnote warn", textContent: `This device reports about ${navigator.deviceMemory} GB: keep the context at ${lowCap()} or less (now ${S.ctx}), or the browser may close the tab under memory pressure.` }) : null);
  // disk and cache: what browseML keeps here, persistent storage, remove after this session, clear (confirmed here)
  const cacheBytes = kept.filter((f) => f.where === "Cache Storage").reduce((n, f) => n + f.bytes, 0);
  const files = kept.length
    ? el("ul", { className: "dadvice" }, ...kept.map((f) => el("li", { className: "ok", textContent: `${f.name} · ${MB(f.bytes)} · ${f.where}${f.where === "HTTP cache" ? " (the browser manages it)" : ""}` })))
    : el("p", { className: "dnote", textContent: "browseML keeps nothing in this browser yet." });
  const after = el("label", { className: "drow" }, el("input", { type: "checkbox", checked: !!S.removeAfterSession, onchange: (e) => set({ removeAfterSession: e.target.checked }) }),
    " remove the model after this session — it goes when this site next opens in a new tab or window (a reload or a link within this tab keeps it)");
  const clearRow = el("div", { className: "drow" });
  if (!confirmClear) clearRow.append(el("button", { type: "button", textContent: `Clear browseML's cache${cacheBytes ? ` (frees ${MB(cacheBytes)})` : ""}`, disabled: !cacheBytes, onclick: () => { confirmClear = true; render(); } }));
  else clearRow.append(el("span", { className: "dnote warn", textContent: `Remove ${MB(cacheBytes)} from this browser? The next browseML answer downloads the model again.` }),
    el("button", { type: "button", className: "primary", textContent: "Yes, clear it", onclick: async () => { const freed = await fetcher.clearCache(); confirmClear = false; await refreshStorage(); alertLine(`cleared: ${MB(freed)} freed`); st.emit(); window.bankmlBrowseCard && window.bankmlBrowseCard.refresh(); } }),
    el("button", { type: "button", textContent: "Keep it", onclick: () => { confirmClear = false; render(); } }));
  const disk = card("Disk and cache",
    kv([["this site's storage", storage && storage.quota ? `${MB(storage.usage)} used of ${(storage.quota / 1e9).toFixed(1)} GB allowed` : "not reported"],
        ["browseML's cache", cacheBytes ? MB(cacheBytes) : "empty"],
        ["kept under pressure", persistedNow === null ? "this browser does not say" : persistedNow ? "yes — persistent storage granted" : "no — the browser may evict it when space runs low", persistedNow ? "ok" : "warn"]]),
    files,
    el("div", { className: "drow" }, el("button", { type: "button", textContent: "Keep it (ask for persistent storage)", disabled: persistedNow !== false,
      onclick: async () => { const p = await fetcher.askPersist(); await refreshStorage(); alertLine(p ? "persistent storage granted" : "the browser did not grant persistent storage (it decides; a bookmarked or installed site is more likely to get it)"); render(); } })),
    after, clearRow);

  // the graphics card: what the browser gives, the controls, and a check of it (browseml-gpu.js, through bankml-chat.js)
  const g = st.gpu, gc = st.gpuCheck, G = window.bankmlGpu;
  const rk = G && g && G.recognise ? G.recognise(g) : null;  // vendor, model and kind, where the browser says
  const k = st.gpuWork;  // the card's work in the engine, or null
  // the card is found first, with no setting taking part; the choices below appear only once one is found
  const found = !!g && (g.webgpu || g.webgl2), usable = !!g && g.webgpu && !g.software;
  const gRows = !g ? [["graphics card", "reading…"]]
    : [["graphics card", G ? G.nameOf(g) : "—"],
       ...(rk && (rk.vendor !== "unknown" || rk.kind !== "unknown") ? [["kind", [rk.vendor !== "unknown" ? rk.vendor : null, { integrated: "integrated (it shares the computer's memory)", discrete: "discrete (its own memory)", software: "a software renderer: the processor, not a card" }[rk.kind]].filter(Boolean).join(" · ")]] : []),
       ["reached through", g.webgpu ? (g.software ? "WebGPU, but a software renderer: the processor, not a card" : "WebGPU") : g.webgl2 ? "WebGL 2" : "nothing: this browser offers neither WebGPU nor WebGL 2", (g.webgpu && !g.software) || g.webgl2 ? "ok" : "warn"],
       ...(g.webgpu ? [[`room for ${browseml.MODEL.title}`, g.holdsModel ? `yes (${MB(browseml.MODEL.bytes)})` : `no: ${MB(browseml.MODEL.bytes)} is over the card's buffer limit`, g.holdsModel ? "ok" : "warn"]] : []),
       ["kernel test", checking ? "running…" : !gc ? "not run yet: press Test the card" : gc.error ? "could not run" : gc.ok ? "✓ passed" : "✗ failed", !gc || checking ? "" : gc.ok ? "ok" : "warn"],
       ["writes answers", k ? `a share: ${Math.round(k.share * 100)}% of each 1-bit matrix's rows, after passing bankML's test · ${k.products_on_card} products on the card so far, the rest on the CPU`
          : !S.gpuShare ? "no: switched off below"
          : !(g.webgpu && !g.software) ? "no: the CPU does (a share needs WebGPU, which this browser does not offer)"
          : !isolated ? "no: the CPU does (a share needs threads, and this page has one)"
          : st.browse ? "no: the card did not pass, or was not faster (see the log)" : "a share, once browseML is loaded and the card passes bankML's test", k ? "ok" : ""]];
  const gpuCard = card("Graphics card",
    kv(gRows),
    ...(found ? [
    el("div", { className: "drow" }, el("button", { type: "button", className: "primary", textContent: checking ? "Testing…" : gc ? "Test the card again" : "Test the card", disabled: checking,
      onclick: async () => { if (!G) return; checking = true; render(); try { await G.check(); } finally { checking = false; render(); } } })),
    // the result, under the button that asked for it: what ran, when, how much, and each case's own line
    el("div", { className: "dresult" + (checking || !gc ? "" : gc.ok ? " ok" : " warn"), role: "status" },
      el("p", { textContent: checking ? "Running bankML's 1-bit kernel on the card…" : !gc ? "No test has run yet." : G.checkLine(gc) }),
      ...(!checking && gc && !gc.error ? [
        el("p", { className: "dresult-meta", textContent: `test ${gc.run || 1} at ${(gc.at || new Date()).toLocaleTimeString()} · ${gc.rows} results in ${gc.cases} cases · ${gc.card_ms < 10 ? gc.card_ms.toFixed(1) : Math.round(gc.card_ms)} ms on the card` }),
        ...(gc.timing ? [cardMeasured(gc)] : [el("ul", {}, ...(gc.lines || []).map((l) => el("li", { textContent: l })))])] : [])),
    el("p", { className: "dnote", textContent: "The test runs bankML's 1-bit kernel on this card and compares 608 results with the CPU's, bit for bit." })] : []),
    // what to do with a card: only where it can be used (WebGPU, a real card)
    ...(usable ? [
      el("h4", { className: "dsub", textContent: "Using this card" }),
    el("label", { className: "dcheck" }, el("input", { type: "checkbox", checked: !!S.gpuShare, onchange: (e) => set({ gpuShare: e.target.checked }) }), el("span", { textContent: "let a card that passes the test compute its share · applies on reload" })),
    el("label", { className: "dctl" }, el("span", { textContent: "which card" }),
      el("select", { onchange: (e) => set({ gpuPower: e.target.value }) },
        el("option", { value: "high-performance", selected: S.gpuPower !== "low-power", textContent: "the fastest (high performance)" }),
        el("option", { value: "low-power", selected: S.gpuPower === "low-power", textContent: "the one that saves power" })),
      el("small", { textContent: "matters where a device has two; the browser decides" })),
      el("p", { className: "dnote", textContent: "A share of the rows goes to the card only after the engine's own test of it, and only where timing shows it faster; the answers are the same bits either way." })] : []));

  // browseML's energy, when the page was served by tools/serve-space.mjs: meter.js read this machine's /__diag
  // around the answer (the chip's RAPL counter and the engine's own threads); otherwise a browser cannot measure it
  function browseEnergy(st) {
    const a = st.answers.filter((x) => x.mode === "browse").slice(-1)[0], D = globalThis.DVMeter;
    if (!a || !D) return card("Energy and this computer", el("p", { className: "dnote", textContent: "Ask browseML once: this card then shows what the answer cost this computer, measured in the page." }));
    const c = a.client || {}, rows = [];
    if (num(a.energy_j) !== null) {
      rows.push(["the processor chip, last answer", D.joules(a.energy_j)], ["per token written", measured(a.joules_per_eval_token, 2, " J")]);
      if (num(a.share_j) !== null) rows.push(["browseML's share (by CPU time)", `${D.joules(a.share_j)}${num(a.share_of_energy) !== null ? ` · ${Math.round(a.share_of_energy * 100)} % of the chip's` : ""}`]);
      rows.push(["engine threads", num(a.cpu_s) === null ? "not measured" : `${a.cpu_s.toFixed(1)} CPU-s over ${(a.total_ms / 1000).toFixed(1)} s`], ["page process peak", num(a.peak_rss) === null ? "not measured" : MB(a.peak_rss)]);
    } else rows.push(["electricity", "a page cannot read it: the browser never tells one"]);
    rows.push(["writing pace", num(c.ups) === null ? "not measured" : `${c.ups.toFixed(2)} tokens/s`],
      ["page memory peak, workers included", num(c.pageMemPeak) === null ? "not reported by this browser" : MB(c.pageMemPeak)],
      ["engine WebAssembly", num(a.wasm_peak) === null ? "—" : MB(a.wasm_peak)],
      ["CPU pressure during it", c.pressureText || "not reported by this browser"],
      ["page main thread", num(c.longMs) === null ? "not reported by this browser" : c.longN ? `blocked ${Math.round(c.longMs)} ms in ${c.longN} long tasks` : "never blocked"],
      ["battery", c.battery ? `${Math.round(c.battery.from * 100)} % → ${Math.round(c.battery.to * 100)} %${c.battery.charging ? ", charging" : ""}` : "not reported by this browser"]);
    return card(num(a.energy_j) !== null ? "Energy and this computer, measured" : "This computer, measured in the page", kv(rows),
      el("p", { className: "dnote", textContent: num(a.energy_j) !== null
        ? "The chip's counter (RAPL) read by this machine's /__diag: the whole chip, what it draws at rest included. browseML's share divides it by CPU time: an attribution, not a reading."
        : "What the browser tells the page about the last answer. Electricity it never tells: serve this page on your computer with node tools/serve-space.mjs (pure Node.js) and the processor's counter is read, with browseML's share." }));
  }
  const o = mode === "local" ? ownRows() : null;
  const energyCard = mode === "local"
    ? card("Energy, measured by your bankML", ...(o ? [kv(o.energy), el("p", { className: "dnote", textContent: o.measuresEnergy ? "The processor's own counter, what it draws at rest included." : "Your bankML cannot read the processor's energy counter. On Linux: ./install.sh power, then restart it." })]
        : [el("p", { className: "dnote", textContent: "Connect to your own bankML to see what each token costs in electricity." })]))
    : mode === "browse" ? browseEnergy(st) : null;
  const ownCard = o ? card("Your bankML, now", kv(o.engine)) : null;
  const adv = card("What to change", el("ul", { className: "dadvice" }, ...advice(S, st).map(([lvl, t]) => el("li", { className: lvl, textContent: t }))));
  const who = card("Who answers", kv(engineRows), engineBtns);

  root.replaceChildren(el("h2", { textContent: "This computer — controls and diagnostics" }),
    el("p", { className: "dlede", role: "status", textContent: notice || `Everything here is measured in this browser and stays in it. ${cores} logical cores · ${isolated ? "cross-origin isolated: threads on" : "not isolated: one thread"}.` }),
    el("p", { className: "dnow", id: "dash-now", textContent: st.activity ? "now: " + st.activity : "now: idle" }),
    el("div", { className: "dgrid" }, who, controls, usage, energyCard, ownCard, mem, gpuCard, disk, adv));
}
// a notice (what a button just did, such as the bytes a clear freed) is state, not a write into the DOM: render() rebuilds
// every card, so a line written straight into .dlede was replaced by the next render before anyone could read it
let alertTimer = null, notice = null;
function alertLine(t) { notice = t; clearTimeout(alertTimer); alertTimer = setTimeout(() => { notice = null; render(); }, 6000); render(); }

/** T mode's diag: the same measurements, as an accordion. */
window.bankmlDiag = async () => {
  await Promise.all([refreshStorage(), refreshOwn()]);
  const S = window.bankmlSettings.get(), st = window.bankmlStats, b = st.browse, last = st.answers.slice(-1)[0], o = ownRows();
  const sec = (title, level, lines) => ({ title, level, lines });
  const adv = advice(S, st);
  return {
    title: `diag · this computer · ${new Date().toLocaleTimeString()} · ${adv.some(([l]) => l === "warn") ? "warn" : "ok"}`,
    sections: [
      sec("processor", isolated ? "ok" : "warn", [`${cores} logical cores`, isolated ? "cross-origin isolated: SharedArrayBuffer, threads available" : "not cross-origin isolated: one thread", `user agent: ${navigator.userAgent}`]),
      sec("engine", b ? "ok" : "warn", b ? [`${b.model} verified · sha256 ${b.sha256}`, `bankML ${b.version} · ${b.threads} thread${b.threads > 1 ? "s" : ""} · context ${b.ctx}`, `engine memory ${MB(browseml.memoryBytes)}`] : ["browseML not loaded"]),
      sec("memory", "ok", [`device: ${navigator.deviceMemory ? `about ${navigator.deviceMemory} GB` : "not reported"}`, `page heap: ${performance.memory ? MB(performance.memory.usedJSHeapSize) : "not reported"}`, `context cache: ${MB(S.ctx * KV_BYTES_PER_TOKEN)}`]),
      sec("storage", storage && storage.quota && storage.usage / storage.quota > 0.8 ? "warn" : "ok", [storage && storage.quota ? `${MB(storage.usage)} of ${(storage.quota / 1e9).toFixed(1)} GB` : "not reported", `model cached: ${storage && storage.model ? MB(storage.model) : "no"}`, `persistent storage: ${persistedNow === null ? "not reported" : persistedNow ? "granted" : "not granted"}`, ...kept.map((f) => `${f.name}: ${MB(f.bytes)} (${f.where})`), `remove after this session: ${S.removeAfterSession ? "on" : "off"}`]),
      sec("speed", last ? "ok" : "warn", last ? [`first token ${fmt(last.ttft_ms / 1000, 1, " s")}`, `reading ${fmt(last.prompt_tps, 1, " tok/s")} (${last.prompt_n ?? "—"} tokens, ${last.cache_n ?? 0} reused)`, `writing ${fmt(last.gen_tps, 2, " tok/s")} (${last.predicted_n ?? "—"} tokens)`] : ["no answer yet"]),
      ...(o ? [sec("energy (your bankML)", o.measuresEnergy ? "ok" : "warn", o.energy.map(([k, v]) => `${k}: ${v}`)), sec("your bankML now", "ok", o.engine.map(([k, v]) => `${k}: ${v}`))] : []),
      sec("what to change", adv.some(([l]) => l === "warn") ? "warn" : "ok", adv.map(([, t]) => t)),
    ],
  };
};

(async () => {
  await refreshStorage();
  render();
  window.addEventListener("bankml:stats", () => { Promise.all([refreshStorage(), refreshOwn()]).then(render); });
  // the live line, without redrawing the cards: it changes every second while something runs
  window.addEventListener("bankml:activity", () => { const n = $("dash-now"); if (n) n.textContent = window.bankmlStats.activity ? "now: " + window.bankmlStats.activity : "now: idle"; });
  setInterval(() => { if (!document.hidden) refreshOwn().then(render); }, 5000);  // the engine's memory and the page's heap move on their own
})();
