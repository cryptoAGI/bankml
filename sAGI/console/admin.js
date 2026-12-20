// SPDX-License-Identifier: MIT OR Apache-2.0
// bankML — what the Admin tab says: the words and the arithmetic, apart from the page so node can check them
// (testing/test_admin_feedback.mjs). Nothing here is drawn as a number unless bankML measured it: an absent reading is
// "not measured", and an engine that is not answering is said to be not answering, never shown as zero.
(function (global) {
  "use strict";
  const has = (v) => v !== null && v !== undefined && !Number.isNaN(+v);
  const n = (v) => Number(v).toLocaleString("en-US");
  const num = (v, d = 1, unit = "") => (has(v) ? `${(+v).toFixed(d)}${unit}` : "not measured");
  const GB = 1e9, MB = 1e6;

  // seconds as people say them: 42 s, 3 min 05 s, 2 h 07 min, 3 d 4 h
  function span(s) {
    if (!has(s) || s < 0) return "not measured";
    s = Math.round(s);
    if (s < 60) return `${s} s`;
    if (s < 3600) return `${Math.floor(s / 60)} min ${String(s % 60).padStart(2, "0")} s`;
    if (s < 86400) return `${Math.floor(s / 3600)} h ${String(Math.floor((s % 3600) / 60)).padStart(2, "0")} min`;
    return `${Math.floor(s / 86400)} d ${Math.floor((s % 86400) / 3600)} h`;
  }
  const hhmmss = (t) => new Date(t * 1000).toTimeString().slice(0, 8);

  // The restart the Apply button started: [class, words]. `now` in seconds.
  function job(j, now) {
    if (!j) return ["", ""];
    if (j.busy) return ["busy", `${j.what || "restarting"} · ${has(j.started) ? span(Math.max(0, now - j.started)) + " so far" : "started"} (the model is hashed again before it answers)`];
    if (j.error) return ["bad", `failed: ${j.error}`];
    if (j.done) return ["ok", `done at ${hhmmss(j.done)}${has(j.started) ? ", in " + span(j.done - j.started) : ""}: the engine restarted, verified`];
    return ["", ""];
  }

  // What the sliders say against what the engine was last started with. `chosen` and `saved`: {threads, ram_gb, gpu_limit}.
  function pending(chosen, saved) {
    if (!saved) return { changed: [], text: "the settings in use are not known yet" };
    const gpu = (v) => (!has(v) ? "not set" : +v === 0 ? "off" : `${Math.round(100 * v)} %`);
    const ram = (v) => (has(v) ? `${(+v).toFixed(1)} GB` : "not set");
    const changed = [];
    if (+chosen.threads !== +saved.threads) changed.push(`threads ${has(saved.threads) ? saved.threads : "not set"} → ${chosen.threads}`);
    if (ram(chosen.ram_gb) !== ram(saved.ram_gb)) changed.push(`RAM ${ram(saved.ram_gb)} → ${ram(chosen.ram_gb)}`);
    if (gpu(chosen.gpu_limit) !== gpu(saved.gpu_limit)) changed.push(`GPU ${gpu(saved.gpu_limit)} → ${gpu(chosen.gpu_limit)}`);
    return { changed, text: changed.length ? `not applied yet: ${changed.join(" · ")}` : "these are the settings the engine was started with" };
  }

  // What a RAM budget buys for the model that is running: [class, words]. `p` is /api/plan's answer.
  function plan(p) {
    if (!p) return ["", ""];
    if (p.error) return ["quiet", p.error];
    if (!p.fits) return ["bad", `${(+p.ram_gb).toFixed(1)} GB cannot hold ${p.model}: it needs at least ${p.min_ram_gb} GB (weights ${p.weights_gb} GB)`];
    return ["quiet", `${(+p.ram_gb).toFixed(1)} GB holds ${p.model}: weights ${p.weights_gb} GB, a ${n(p.ctx)}-token context (${p.kv_gb} GB)`];
  }

  const SENSOR = { ok: "read", locked: "there, but only root may read it: ./install.sh power", none: "this processor has none Linux can read" };
  const CORE = { ok: "read", "one-core": "not measured: this AMD processor's counter covers one core alone", locked: "not measured: only root may read it (./install.sh power)", none: "not measured: this processor has no counter for them" };
  const BATT = { mains: "not measured: plugged in, the battery measures nothing (unplug to measure)", silent: "not measured: the battery reports neither power nor current", none: "not measured: no battery" };

  // The rows of "Now": [[what, value, class]]. u = /bankml/usage, m = /bankml/metrics, sv = /bankml (hashed_at: when the model was verified),
  // last = the last real answer's record, o = {read: when this was read (s), now, failed: the console could not be read}.
  function now(u, m, sv, last, o = {}) {
    const up = !!(u && m), rows = [], lim = up ? u.gpu_limiter : null;
    const age = has(o.read) && has(o.now) ? Math.max(0, o.now - o.read) : null;
    rows.push(["engine", up ? `answering${sv && has(sv.hashed_at) && has(o.now) ? " · model verified " + span(Math.max(0, o.now - sv.hashed_at)) + " ago" : ""}`
      : "not answering: is bankml serve running? (./install.sh status)", up ? "ok" : "bad"]);
    if (!up) {
      rows.push(["read", o.failed ? `the console did not answer${age !== null ? "; last read " + span(age) + " ago" : ""}` : (has(o.read) ? `at ${hhmmss(o.read)}` : "not yet"), o.failed ? "bad" : ""]);
      return rows;
    }
    const t = m.since_start || null, src = t || m;
    const computed = has(src.computed_prompt_tokens) ? `${n(src.computed_prompt_tokens)} computed, ${n(src.cached_tokens)} cached` : null;
    rows.push([t ? "answers since the engine started" : "answers kept", has(src.completions) ? n(src.completions) : n((m.records || []).length), ""]);
    rows.push(["tokens read", has(src.prompt_tokens) ? `${n(src.prompt_tokens)}${computed ? " · " + computed : ""}` : "not measured", ""]);
    rows.push(["tokens written", has(src.completion_tokens) ? n(src.completion_tokens) : "not measured", ""]);
    const l = last || {};
    rows.push(["last answer", has(l.completion_tokens) ? `${n(l.prompt_tokens)} read, ${n(l.cached_tokens || 0)} cached · ${n(l.completion_tokens)} written` : "none yet", ""]);
    rows.push(["first token, last answer", num(l.ttft_ms, 0, " ms"), ""]);
    rows.push(["reading · writing", has(l.prompt_tps) || has(l.eval_tps) ? `${num(l.prompt_tps, 1)} · ${num(l.eval_tps, 1)} tok/s` : "not measured", ""]);
    rows.push(["CPU", has(u.cpu_percent) ? `${(+u.cpu_percent).toFixed(0)} %${has(u.cores) ? ` of ${(100 * u.cores).toFixed(0)} % (${u.cores} cores)` : ""}` : "not measured", ""]);
    rows.push(["memory held", has(u.rss_bytes) ? `${(u.rss_bytes / GB).toFixed(2)} GB` : "not measured", ""]);
    const low = has(u.mem_available_bytes) && u.mem_available_bytes < 0.4 * GB;
    rows.push(["memory available", has(u.mem_available_bytes) ? `${(u.mem_available_bytes / GB).toFixed(2)} GB${has(u.mem_total_bytes) ? " of " + (u.mem_total_bytes / GB).toFixed(1) : ""}${low ? " · low" : ""}` : "not measured", low ? "bad" : ""]);
    rows.push(["GPU", lim ? `${(100 * lim.limit).toFixed(0)} % limit · ${(lim.allocated_bytes / MB).toFixed(0)} MB held` : "no card in use", ""]);
    rows.push(["energy counter", SENSOR[u.package_sensor] || "not reported", u.package_sensor === "ok" ? "ok" : ""]);
    if (u.core_sensor) rows.push(["its cores' part", CORE[u.core_sensor] || "not reported", u.core_sensor === "ok" ? "ok" : ""]);
    if (u.battery_sensor) rows.push(["whole computer", has(u.battery_watts) ? `${(+u.battery_watts).toFixed(1)} W from the battery` : BATT[u.battery_sensor] || "not reported", u.battery_sensor === "ok" ? "ok" : ""]);
    const stale = o.failed || (age !== null && age > 10);
    rows.push(["read", has(o.read) ? `at ${hhmmss(o.read)}${stale ? ` · ${span(age)} ago, the console is not answering` : ""}` : "not yet", stale ? "bad" : ""]);
    return rows;
  }

  global.BankmlAdmin = { job, pending, plan, now, span };
})(typeof window !== "undefined" ? window : globalThis);
