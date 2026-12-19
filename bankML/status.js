// SPDX-License-Identifier: MIT OR Apache-2.0
// The engine's status, drawn from `GET /bankml/status`: checks, CPU, memory, disk, GPU, the answers measured and the
// engine's own log. One renderer for two pages: bankml serve's own page (GET / from a browser, this file inlined)
// and the bankML console's Engine tab (served as /engine.js). Text only: nothing the engine returns becomes markup.
(function (global) {
  "use strict";
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined && text !== null) e.textContent = text; return e; };
  const gb = (b) => (b === null || b === undefined ? "not measured" : (b / 1e9).toFixed(2) + " GB");
  const num = (v, d = 1, unit = "") => (v === null || v === undefined || Number.isNaN(+v) ? "not measured" : (+v).toFixed(d) + unit);
  const short = (h, n = 16) => (h ? String(h).slice(0, n) + "…" : "—");
  const LEVEL = ["error", "warn", "info", "debug"];

  function card(title, rows, extra) {
    const c = el("section", "bs-card");
    c.append(el("h3", null, title));
    const dl = el("dl", "bs-facts");
    for (const [k, v] of rows) { dl.append(el("dt", null, k), el("dd", null, v)); }
    c.append(dl);
    if (extra) c.append(extra);
    return c;
  }
  function meter(used, total, label) {
    const w = el("div", "bs-meter");
    const f = el("span", "bs-fill");
    if (used !== null && used !== undefined && total) f.style.width = Math.min(100, (100 * used) / total).toFixed(1) + "%";
    w.append(f);
    const box = el("div", "bs-meterbox");
    box.append(w, el("span", "bs-meterlabel", label));
    return box;
  }

  // ── power: what the engine measured, worked out but never estimated ──────────────────────────────────────────
  const ok = (v) => typeof v === "number" && Number.isFinite(v);
  const median = (a) => { const s = a.slice().sort((x, y) => x - y), n = s.length; return n ? (n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2) : null; };
  const over = (j, ms) => (ok(j) && ok(ms) && ms > 0 ? j / (ms / 1e3) : null);
  const joules = (j) => (!ok(j) ? "not measured" : j >= 3600 ? (j / 3600).toFixed(2) + " Wh" : j.toFixed(j < 10 ? 2 : j < 100 ? 1 : 0) + " J");
  const SENSOR = {
    locked: "the processor's energy counter is there, but only root may read it: run ./install.sh power once",
    none: "this machine has no processor energy counter that Linux can read (a virtual machine usually has none)",
  };
  // why the cores' part and the whole computer are not measured, as the engine says it (after 0.4.93)
  const CORES = {
    "one-core": "not measured: this AMD processor's counter covers one core alone",
    locked: "not measured: only root may read the counter (./install.sh power)",
    none: "not measured: this processor has no counter for its cores",
  };
  const BATTERY = {
    mains: "not measured: plugged in, the battery measures nothing (unplug to measure)",
    silent: "not measured: the battery reports neither power nor current",
    none: "not measured: this computer has no battery",
  };

  // one token asked for is the console preparing the engine (its warmer), not an answer somebody read
  const isAnswer = (r) => !(r.completion_tokens <= 1 && r.finish === "length");
  /** From `usage` and `metrics`: the last answer's energy and watts in its two parts, and how it compares. */
  function powerOf(u, m) {
    const every = (m.records || []).filter((r) => ok(r.energy_j)), all = every.filter(isAnswer), r = all[all.length - 1] || null;
    const sum = (k) => { const v = every.map((x) => x[k]).filter(ok); return v.length ? v.reduce((a, b) => a + b, 0) : null; };
    // like with like: earlier answers of the same model, by the writing alone (a long prompt would hide it)
    const before = r ? all.slice(0, -1).filter((x) => x.model === r.model && ok(x.joules_per_eval_token)).map((x) => x.joules_per_eval_token) : [];
    const usual = before.length >= 3 ? median(before) : null;
    return {
      last: r, answers: all, count: all.length, other: every.length - all.length, total: sum("energy_j"), reading: sum("prompt_j"), writing: sum("eval_j"), usual,
      readWatts: r && over(r.prompt_j, r.prompt_ms), writeWatts: r && over(r.eval_j, r.eval_ms),
      change: r && ok(usual) && usual > 0 && ok(r.joules_per_eval_token) ? r.joules_per_eval_token / usual - 1 : null,
    };
  }
  function supply(u) {
    const charge = ok(u.battery_percent) ? ", battery at " + u.battery_percent + " %" : "";
    return u.power_source === "mains" ? "plugged in" + charge : u.power_source === "battery" ? "on battery" + charge : "not reported";
  }
  function powerRows(u, m) {
    const p = powerOf(u, m), r = p.last || {};
    const whole = ok(u.battery_watts) ? num(u.battery_watts, 1, " W") : BATTERY[u.battery_sensor] || (u.power_source === "mains" ? BATTERY.mains : "not measured");
    const rows = [["processor chip now", num(u.package_watts, 1, " W")]];
    // an engine that gives no reason (0.4.93 and before) keeps the row out, as it did; one that does always shows it
    if (ok(u.core_watts)) rows.push(["of it, the CPU cores", num(u.core_watts, 1, " W")]);
    else if (u.core_sensor) rows.push(["of it, the CPU cores", CORES[u.core_sensor] || "not measured"]);
    rows.push(["whole computer now", whole], ["power supply", supply(u)], ["last answer", joules(r.energy_j)]);
    const part = (j, w, t) => (ok(j) ? joules(j) + (ok(w) ? " at " + w.toFixed(1) + " W" : "") + (ok(t) ? " · " + t.toFixed(2) + " J per token" : "") : "not measured");
    rows.push(["reading the prompt", part(r.prompt_j, p.readWatts, r.joules_per_prompt_token)], ["writing the answer", part(r.eval_j, p.writeWatts, r.joules_per_eval_token)]);
    rows.push(["against the usual", p.change === null ? "needs 3 earlier answers of this model" :
      (Math.abs(p.change) < 0.005 ? "the same" : Math.abs(100 * p.change).toFixed(0) + " % " + (p.change > 0 ? "more" : "less")) + " per token written (median " + p.usual.toFixed(2) + " J)"]);
    rows.push(["tokens written per Wh", ok(r.joules_per_eval_token) && r.joules_per_eval_token > 0 ? Math.round(3600 / r.joules_per_eval_token).toLocaleString("en-US") : "not measured"]);
    rows.push(["all " + p.count + " answers measured" + (p.other ? ", and " + p.other + " warm-up" + (p.other > 1 ? "s" : "") : ""), ok(p.total) ? joules(p.total) : "none yet"]);
    // the sums above cover the answers kept (the last 256); the engine's own sums since it started forget nothing
    const t = m.since_start;
    if (t) rows.push(["since the engine started", ok(t.energy_j) && t.measured > 0 ? joules(t.energy_j) + " over " + t.measured.toLocaleString("en-US") + " measured" +
      (ok(t.joules_per_token) ? " · " + t.joules_per_token.toFixed(2) + " J per token written, reading included" : "") : "none measured yet"]);
    return rows;
  }
  /** The rows of "Answers measured": counts since the engine started when it reports them (after 0.4.93), else over the answers kept. */
  function answerRows(m) {
    const recs = m.records || [], last = recs.filter(isAnswer).slice(-1)[0] || {}, t = m.since_start, src = t || m, n = (v) => Number(v).toLocaleString("en-US");
    const parts = ok(src.computed_prompt_tokens) && ok(src.cached_tokens) ? " · " + n(src.computed_prompt_tokens) + " computed, " + n(src.cached_tokens) + " cached" : "";
    const rows = t ? [["requests since the engine started", n(t.completions)], ["of them kept" + (ok(m.keep) ? " (at most " + m.keep + ")" : ""), String(recs.length)]] : [["answers", String(recs.length)]];
    rows.push(["tokens read", ok(src.prompt_tokens) ? n(src.prompt_tokens) + parts : "not measured"], ["tokens written", ok(src.completion_tokens) ? n(src.completion_tokens) : "not measured"],
      ["last: time to first token", num(last.ttft_ms, 0, " ms")], ["last: prompt", num(last.prompt_tps, 2, " tok/s")], ["last: generation", num(last.eval_tps, 2, " tok/s")]);
    return rows;
  }
  /** One bar for each of the last answers: the energy of reading below, of writing above. */
  function energyBars(m) {
    const rs = powerOf({}, m).answers.filter((r) => ok(r.prompt_j) && ok(r.eval_j)).slice(-32);
    if (!rs.length) return null;
    const box = el("div", "bs-energy"), bars = el("div", "bs-bars"), top = Math.max(1e-9, ...rs.map((r) => r.prompt_j + r.eval_j));
    bars.setAttribute("role", "img");
    bars.setAttribute("aria-label", "energy of the last " + rs.length + " answers, at most " + joules(top) + "; the last one " + joules(rs[rs.length - 1].energy_j));
    for (const r of rs) {
      const b = el("span", "bs-bar");
      b.title = new Date(r.at * 1000).toTimeString().slice(0, 8) + " · " + joules(r.prompt_j) + " reading " + r.prompt_tokens + " tokens (" + r.cached_tokens + " cached) · " + joules(r.eval_j) + " writing " + r.completion_tokens;
      for (const [cls, j] of [["bs-write", r.eval_j], ["bs-read", r.prompt_j]]) { const f = el("span", cls); f.style.height = ((100 * j) / top).toFixed(2) + "%"; b.append(f); }
      bars.append(b);
    }
    const key = el("div", "bs-key");
    key.append(el("span", "bs-k-read", "reading"), el("span", "bs-k-write", "writing"), el("span", null, "last " + rs.length + " answers · tallest " + joules(top)));
    box.append(bars, key);
    return box;
  }
  /** The power card, for this page and the console's Admin tab. */
  function power(u, m) {
    const more = el("div");
    const bars = energyBars(m);
    if (bars) more.append(bars);
    const why = !ok(u.package_watts) && SENSOR[u.package_sensor];
    more.append(el("p", "bs-note", why ? "Not measured: " + why + "." :
      "The chip's counter includes everything running on this processor and its built-in GPU, not bankML alone; the screen, memory and disk are outside it."));
    const c = card("Power", powerRows(u, m), more);
    c.classList.add("bs-power");
    return c;
  }

  function render(root, s) {
    root.textContent = "";
    const u = s.usage || {}, m = s.metrics || {}, v = s.verified || {};
    // the checks first: what to act on
    const checks = el("ul", "bs-checks");
    for (const c of s.checks || []) {
      const li = el("li", "bs-" + c.level);
      li.append(el("span", "bs-mark", c.level === "ok" ? "✓" : c.level === "warn" ? "!" : c.level === "bad" ? "✗" : "·"), el("span", "bs-name", c.check), el("span", "bs-seen", c.seen));
      checks.append(li);
    }
    root.append(checks);
    const grid = el("div", "bs-grid");
    grid.append(card("Engine", [
      ["bankML", s.bankml], ["model", (v.name || "—") + " · " + (v.arch || "")], ["sha256", short(v.model_sha256)],
      ["guard", v.guard || "none"], ["native", s.serve && s.serve.native ? "yes: bankML's own forward pass" : "no: llama-server behind the gate"],
      ["listening", (s.serve && s.serve.listen) || "—"], ["up", num(s.serve && s.serve.uptime_s, 0, " s")],
      ["threads", (s.serve && s.serve.threads) || "default"], ["KV cache", (s.serve && s.serve.cache_type) || "f16"],
    ]));
    const cpu = s.cpu || {};
    const mhz = cpu.mhz || [];
    grid.append(card("CPU", [
      ["processor", cpu.model || "not measured"], ["logical CPUs", String(cpu.logical || "—")],
      ["clock now", mhz.length ? mhz.map((x) => Math.round(x)).join(" · ") + " MHz" : "not measured"],
      ["bankML uses", num(u.cpu_percent, 0, " % of one core")],
    ]));
    grid.append(power(u, m));
    grid.append(card("Memory", [
      ["total", gb(u.mem_total_bytes)], ["available", gb(u.mem_available_bytes)], ["bankML holds (RSS)", gb(u.rss_bytes)],
      ["swap used", u.swap_total_bytes ? gb(u.swap_total_bytes - u.swap_free_bytes) + " of " + gb(u.swap_total_bytes) : "no swap"],
    ], meter(u.mem_total_bytes - u.mem_available_bytes, u.mem_total_bytes, "in use")));
    const d = s.disk || {};
    grid.append(card("Disk", [
      ["model file", gb(d.model_bytes)], ["on", d.path || "—"], ["total", gb(d.total_bytes)], ["available", gb(d.available_bytes)],
      ["bankML read", gb(d.read_bytes)], ["bankML wrote", gb(d.write_bytes)],
    ], meter(d.total_bytes - d.available_bytes, d.total_bytes, "in use")));
    const gpus = u.gpus || [];
    const lim = u.gpu_limiter || {};
    const gpuRows = gpus.length ? gpus.flatMap((g) => [
      [g.card + " (" + (g.driver || "?") + ")", num(g.busy_percent, 0, " % busy")],
      ["VRAM", gb(g.vram_used_bytes) + " of " + gb(g.vram_total_bytes)],
      ["GTT", gb(g.gtt_used_bytes) + " of " + gb(g.gtt_total_bytes)],
    ]) : [["cards", "none found"]];
    gpuRows.push(["bankML's limit", lim.limit === undefined || lim.limit === null ? "not set" : num(lim.limit * 100, 0, " % of memory and time")]);
    gpuRows.push(["bankML holds", gb(lim.allocated_bytes)]);
    grid.append(card("GPU", gpuRows));
    grid.append(card("Answers measured", answerRows(m)));
    root.append(grid);
    const lh = el("h3", "bs-loghead", "Engine log — newest last");
    const pre = el("pre", "bs-log");
    pre.textContent = (s.log || []).map((l) => new Date(l.at * 1000).toTimeString().slice(0, 8) + " " + (LEVEL[l.level] || l.level).padEnd(5) + " " + l.msg).join("\n") || "nothing logged yet";
    root.append(lh, pre);
    root.append(el("p", "bs-foot", "GET /bankml/status · every reading measured now, \"not measured\" when it was not · " + new Date((s.at || 0) * 1000).toLocaleTimeString()));
  }

  global.BankmlStatus = { render, isAnswer, power, powerOf, powerRows, answerRows, joules };
})(typeof window !== "undefined" ? window : this);
