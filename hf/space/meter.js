// SPDX-License-Identifier: MIT OR Apache-2.0
// meter.js: what work in a page's Web Worker costs the computer it runs on, measured while it runs. bankML's joule
// meter (bankML/sys.rs, bankML/status.js), brought to the page and taken further: the worker's own threads, and the
// readings a browser gives a page by itself, so that the client sees its own diagnostics wherever the page is served.
//
// ONE FILE, TWO HOMES, kept byte-identical (licensed as bankML is, so both may carry it):
//   DeltaVerse  contract.deployer/meter.js   the deployer's Compile (solc, one thread)
//   bankml      hf/space/meter.js            browseML's answers (bankML's WebAssembly engine, its threads)
// An advance made in one home is made in the other in the same change; `cmp` the two files to check.
// Its counterpart on the machine is diag.mjs (DeltaVerse scripts/diag.mjs, bankml tools/diag.mjs), also identical.
//
// Two layers of readings:
// 1. In the page, always (client-side, any host, Hugging Face included):
//    · the page's whole memory, its workers included: performance.measureUserAgentSpecificMemory() (Chromium, in a
//      cross-origin isolated page), with its peak;
//    · the work's WebAssembly memory, live (opts.wasm), and the page's JavaScript heap (Chromium);
//    · the CPU as the browser rates it: the Compute Pressure state (nominal · fair · serious · critical) and the time
//      spent in each; the page's main thread: the time long tasks blocked it;
//    · the battery (where the browser reports it): its level and charging, and the change over the work;
//    · the work's own pace in its units (opts.unit, e.g. tokens), against the last run of the same input.
// 2. On this machine, when the page's server answers GET /__diag (diag.mjs): /proc/stat, /proc/meminfo, the processor's
//    RAPL energy counters, the battery, and the browser's DedicatedWorker threads (Chromium names a page's Web Worker
//    threads so; the work runs in them, so their CPU time is the work's own). Only this layer can give watts and joules:
//    a browser never tells a page its electricity.
// Nothing is estimated. A reading that cannot be taken says "not measured" or "not reported by this browser".
//
// The bar moves with the work. With /__diag, its stripe advances by each working thread's share of its core. In the page
// alone, by the work's pace in its units over the last run's pace, once units come; before them, at a steady pace.
// The fill: CPU time over the last run's (with /__diag), else units over opts.total, else time over the last run's.
/* global PressureObserver */
(function (g) {
  'use strict';
  var PERIOD = 1.15;                 // seconds for one sweep of the stripe at full speed
  var probe = null;                  // null: not tried; false: no /__diag here; true: answering
  var pressure = null;               // the Compute Pressure state, where the browser has the API
  var runs = [];                     // the runs measuring now (long tasks are counted into each)
  try {
    if (typeof PressureObserver === 'function') {
      new PressureObserver(function (rs) { if (rs.length) pressure = rs[rs.length - 1].state; }).observe('cpu', { sampleInterval: 1000 }).catch(function () {});
    }
  } catch (e) { /* no permission or no API */ }
  var longTasks = false;
  try {
    if (typeof PerformanceObserver === 'function' && (PerformanceObserver.supportedEntryTypes || []).indexOf('longtask') >= 0) {
      new PerformanceObserver(function (l) { l.getEntries().forEach(function (e) { runs.forEach(function (m) { m.longMs += e.duration; m.longN++; }); }); }).observe({ type: 'longtask' });
      longTasks = true;
    }
  } catch (e) { /* no long-task timing */ }
  var battery = null;                // the BatteryManager, where the browser gives one
  try { if (navigator.getBattery) navigator.getBattery().then(function (b) { battery = b; }, function () {}); } catch (e) { /* none */ }
  var uaMemory = typeof performance !== 'undefined' && typeof performance.measureUserAgentSpecificMemory === 'function' && g.crossOriginIsolated;

  function ok(x) { return typeof x === 'number' && isFinite(x); }
  function mb(n) { return !ok(n) ? 'not measured' : n >= 1073741824 ? (n / 1073741824).toFixed(2) + ' GB' : Math.round(n / 1048576) + ' MB'; }
  function joules(j) { return !ok(j) ? 'not measured' : j >= 3600 ? (j / 3600).toFixed(2) + ' Wh' : j.toFixed(j < 10 ? 2 : j < 100 ? 1 : 0) + ' J'; }
  function pct(x) { return ok(x) ? Math.round(x * 100) + ' %' : 'not measured'; }
  function secs(s) { return s < 60 ? s.toFixed(1) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s'; }
  function mk(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }
  function batt() { return battery ? { level: battery.level, charging: battery.charging } : null; }
  function shares(t) { var all = 0, k; for (k in t) all += t[k]; if (!all) return null; var o = {}; for (k in t) o[k] = t[k] / all; return o; }
  function pressureText(t) {
    var s = shares(t); if (!s) return null;
    return ['nominal', 'fair', 'serious', 'critical'].filter(function (k) { return s[k]; }).map(function (k) { return k + ' ' + Math.round(s[k] * 100) + ' %'; }).join(' · ');
  }

  function sample() {
    if (probe === false) return Promise.resolve(null);
    return fetch('/__diag', { cache: 'no-store' }).then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (d) { probe = true; return d; }, function () { probe = false; return null; });
  }
  function rapl(a, b, which) {
    var x = a.rapl[which], y = b.rapl[which];
    if (!ok(x) || !ok(y)) return null;
    var d = y - x; if (d < 0 && ok(b.rapl.range)) d += b.rapl.range;   // the counter wrapped
    return d >= 0 ? d / 1e6 : null;
  }
  function threads(d) { var m = {}; (d.procs || []).forEach(function (p) { p.workers.forEach(function (w) { m[w.tid] = { pid: p.pid, ticks: w.ticks }; }); }); return m; }
  function procOf(d, pid) { return (d.procs || []).filter(function (p) { return p.pid === pid; })[0] || null; }

  /** What each run cost, by its input, so the next one has a measure to fill against. */
  function remembered(key) { try { return JSON.parse(localStorage.getItem('dvmeter:' + key) || 'null'); } catch (e) { return null; } }
  function remember(key, v) { try { localStorage.setItem('dvmeter:' + key, JSON.stringify(v)); } catch (e) { /* private mode */ } }

  /**
   * start(opts): begins measuring. Returns { node, units(n), stop(extra) }.
   *   key         names the input (the bar compares runs of the same key)
   *   noun        names the work ('compiler', 'engine')
   *   allThreads  with /__diag, sum every DedicatedWorker thread of the page's process (browseML's threads), else the busiest
   *   unit        the work's unit ('tokens'); units(n) adds n done; total, the most there will be (the fill)
   *   wasm        a function giving the work's WebAssembly memory now, in bytes
   * node is one DOM element that keeps itself up to date (move it between redraws, never rebuild it); it need not be
   * shown. stop({ wasmBytes }) ends the run and returns its summary.
   */
  function start(opts) {
    var key = opts.key, before = remembered(key), noun = opts.noun || 'compiler', all = !!opts.allThreads, unit = opts.unit || null;
    var m = { t0: performance.now(), first: null, prev: null, last: null, tid: null, pid: null, work: 0, rate: null, share: null, busy: 0, pos: 0,
              peakRss: null, peakUsed: null, minAvail: null, swapPeak: null, joules: null, series: [], running: true,
              longMs: 0, longN: 0, ptime: {}, lastTick: performance.now(), ua: null, uaPeak: null, uaBusy: false,
              wasmPeak: null, battStart: batt(), units: 0, firstUnitAt: null, pace: [], ups: null };
    runs.push(m);
    var node = mk('div', 'meter'), bar = mk('div', 'cbar busy meterbar'), fill = mk('b'), stripe = mk('i');
    bar.setAttribute('role', 'progressbar'); bar.setAttribute('aria-label', noun + ' at work');
    bar.append(fill, stripe);
    var grid = mk('dl', 'mgrid'), cv = mk('canvas', 'mspark'), foot = mk('p', 'small muted');
    cv.width = 320; cv.height = 40; cv.setAttribute('aria-hidden', 'true');
    var legend = mk('p', 'small muted mkey', 'lines: the ' + noun + '\'s pace · the chip\'s watts, where measured (scaled to the highest) · memory in use');
    node.append(bar, grid, cv, legend, foot);

    function wasmNow() { var w = null; try { w = opts.wasm ? opts.wasm() : null; } catch (e) { w = null; } if (ok(w) && w > 0) m.wasmPeak = Math.max(m.wasmPeak || 0, w); return ok(w) && w > 0 ? w : null; }
    function row(k, v, cls) { grid.append(mk('dt', '', k), mk('dd', cls || '', v)); }
    function draw() {
      grid.textContent = '';
      row('time', secs((performance.now() - m.t0) / 1000));
      if (unit) row(noun + ' pace', m.units ? m.units + ' ' + unit + (ok(m.ups) ? ' · ' + m.ups.toFixed(2) + ' ' + unit + '/s' : '') + (before && ok(before.ups) && ok(m.ups) ? ' · ' + Math.round(100 * m.ups / before.ups) + ' % of the last run\'s' : '') : 'no ' + unit + ' yet');
      if (probe === true && m.last) {
        var L = m.last, P = m.thisProc;
        row(noun + (all ? ' threads' : ' thread'), m.tid ? pct(m.rate) + ' of one core' + (all && m.busy ? ' over ' + m.busy + ' thread' + (m.busy === 1 ? '' : 's') : '') + ' · ' + m.work.toFixed(1) + ' CPU-s' : 'looking for it …');
        row('machine CPU', pct(m.machineCpu) + ' of ' + (L.cores || '?') + ' cores');
        row('page process RAM', P ? mb(P.rss) + (m.peakRss ? ' · peak ' + mb(m.peakRss) : '') : 'not measured');
        row('machine RAM', ok(L.mem.total) && ok(L.mem.available) ? mb(L.mem.total - L.mem.available) + ' used of ' + mb(L.mem.total) + ' · ' + mb(L.mem.available) + ' free' : 'not measured',
          ok(L.mem.available) && L.mem.available < 0.1 * L.mem.total ? 'warn' : '');
        if (ok(L.mem.swapTotal) && L.mem.swapTotal > 0) row('swap', mb(L.mem.swapTotal - L.mem.swapFree) + ' of ' + mb(L.mem.swapTotal), L.mem.swapFree < 0.1 * L.mem.swapTotal ? 'warn' : '');
        row('processor chip', ok(m.watts) ? m.watts.toFixed(1) + ' W now · ' + joules(m.joules) + ' so far' : 'not measured (the RAPL counter is not readable)');
        if (ok(m.coreWatts)) row('of it, the CPU cores', m.coreWatts.toFixed(1) + ' W');
        (m.others || []).forEach(function (x) { if (ok(x.w)) row('of it, ' + x.name, x.w.toFixed(1) + ' W'); });
        if (ok(m.powerShare)) row('the ' + noun + '\'s share of the chip', pct(m.powerShare) + ' of the CPU work' + (ok(m.attribW) ? ' → ' + m.attribW.toFixed(1) + ' W now · ' + joules(m.attribJ) + ' so far' : '') + ' (attributed by CPU time)');
        if (L.battery && ok(L.battery.watts)) row('whole computer, on battery', L.battery.watts.toFixed(1) + ' W');
        var temps = []; (L.sensors || []).forEach(function (s) { s.temp.slice(0, 1).forEach(function (t) { temps.push(s.name + ' ' + t.label + ' ' + t.c.toFixed(0) + ' °C'); }); });
        if (temps.length) row('temperatures', temps.join(' · '), (L.sensors || []).some(function (s) { return s.temp.some(function (t) { return t.c >= 90; }); }) ? 'warn' : '');
        var fq = (L.freq || []).filter(ok); if (fq.length) row('CPU clocks', fq.map(function (x) { return Math.round(x); }).join(' · ') + ' MHz');
        if (L.load) row('load average', L.load.map(function (x) { return x.toFixed(2); }).join(' · ') + ' (1 · 5 · 15 min)');
        if (m.psi && (ok(m.psi.cpu) || ok(m.psi.memory) || ok(m.psi.io))) row('stalled (some task waiting)', 'CPU ' + pct(m.psi.cpu) + ' · memory ' + pct(m.psi.memory) + ' · disk ' + pct(m.psi.io), (m.psi.memory || 0) > 0.1 ? 'warn' : '');
        (L.gpus || []).forEach(function (x) { row('graphics ' + x.card, x.busy + ' % busy'); });
        (L.sensors || []).forEach(function (s) { s.power.forEach(function (p) { row(s.name + ' ' + p.label, p.w.toFixed(1) + ' W'); }); s.fan.forEach(function (f) { row(s.name + ' ' + f.label, f.rpm + ' rpm'); }); });
        if (P) row('page process', (P.threads ? P.threads + ' threads' : '') + (ok(m.ctxRate) ? ' · ' + Math.round(m.ctxRate) + ' context switches/s' : '') + (ok(P.read) ? ' · disk read ' + mb(P.read) + ', written ' + mb(P.write) : ''));
      }
      // the page's own readings: these show wherever the page is served
      row('page memory, workers included', uaMemory ? (ok(m.ua) ? mb(m.ua) + ' · peak ' + mb(m.uaPeak) : 'measuring …') : 'not reported by this browser');
      var w = wasmNow(); if (opts.wasm) row(noun + ' WebAssembly', w ? mb(w) : 'not loaded');
      if (performance.memory) row('page JavaScript heap', mb(performance.memory.usedJSHeapSize));
      var pt = pressureText(m.ptime);
      row('CPU pressure', typeof PressureObserver !== 'function' ? 'not reported by this browser' : pressure ? pressure + (pt ? ' now · ' + pt + ' of the time' : '') : performance.now() - m.t0 < 3000 ? 'waiting for the browser …' : 'the browser gives this page no reading',
        pressure === 'serious' || pressure === 'critical' ? 'warn' : '');
      row('page main thread', longTasks ? (m.longN ? 'blocked ' + Math.round(m.longMs) + ' ms in ' + m.longN + ' long task' + (m.longN === 1 ? '' : 's') : 'never blocked') : 'not reported by this browser');
      var b = batt();
      row('battery', b ? Math.round(b.level * 100) + ' % · ' + (b.charging ? 'charging' : 'on battery') + (m.battStart && m.battStart.level !== b.level ? ' · ' + (b.level > m.battStart.level ? '+' : '') + Math.round((b.level - m.battStart.level) * 100) + ' % since the start' : '') : 'not reported by this browser');
      if (probe === false) row('electricity', 'a page cannot read it: the browser never tells one. Served by a local server with /__diag (diag.mjs), the processor\'s counter is read.', 'muted');
      if (navigator.deviceMemory || navigator.hardwareConcurrency) row('device, as the browser reports it', (navigator.hardwareConcurrency ? navigator.hardwareConcurrency + ' logical CPUs' : '') + (navigator.deviceMemory ? ' · about ' + navigator.deviceMemory + ' GB' : ''), 'muted');
      var pace = probe === true ? 'The stripe runs as fast as the ' + noun + ' gets the CPU.' : unit ? 'The stripe runs at the ' + noun + '\'s pace in ' + unit + ' against the last run\'s, once ' + unit + ' come.' : 'The stripe runs at a steady pace.';
      foot.textContent = (before ? 'The last run of this input: ' + (ok(before.cpu_s) && before.measured ? before.cpu_s.toFixed(1) + ' CPU-s in ' : '') + secs(before.wall_s) + (ok(before.joules) ? ', ' + joules(before.joules) : '') + (ok(before.ups) ? ', ' + before.ups.toFixed(2) + ' ' + unit + '/s' : '') + '. ' : '') + pace;
      spark();
    }
    function spark() {
      var c = cv.getContext && cv.getContext('2d'); if (!c) return;
      var s = m.series, W = cv.width, H = cv.height, css = getComputedStyle(node); c.clearRect(0, 0, W, H);
      if (s.length < 2) return;
      var maxW = Math.max.apply(null, s.map(function (x) { return x.w || 0; }).concat([1]));
      function line(f, color) { c.beginPath(); s.forEach(function (x, i) { var X = i * W / (s.length - 1), Y = H - 2 - Math.max(0, Math.min(1, f(x))) * (H - 4); if (i) c.lineTo(X, Y); else c.moveTo(X, Y); }); c.strokeStyle = color; c.lineWidth = 1.5; c.stroke(); }
      line(function (x) { return x.cpu || 0; }, css.getPropertyValue('--brand').trim() || '#5ad1b3');
      line(function (x) { return (x.w || 0) / maxW; }, css.getPropertyValue('--warn').trim() || '#e8b34b');
      line(function (x) { return x.mem || 0; }, '#8aa0ff');
    }
    function clientTick() {   // the page's own readings, every tick, whatever the host
      var now = performance.now();
      if (pressure) m.ptime[pressure] = (m.ptime[pressure] || 0) + (now - m.lastTick);
      m.lastTick = now;
      var cut = now - 2000; while (m.pace.length && m.pace[0].t < cut) m.pace.shift();   // pace over the last 2 s
      if (m.pace.length >= 2) { var a = m.pace[0], z = m.pace[m.pace.length - 1]; m.ups = z.t > a.t ? (z.n - a.n) / ((z.t - a.t) / 1000) : m.ups; }
      if (uaMemory && !m.uaBusy) {
        m.uaBusy = true;
        performance.measureUserAgentSpecificMemory().then(function (r) { m.ua = r.bytes; m.uaPeak = Math.max(m.uaPeak || 0, r.bytes); }, function () { uaMemory = false; }).then(function () { m.uaBusy = false; });
      }
      if (probe !== true) {
        var share = unit && ok(m.ups) && before && ok(before.ups) && before.ups > 0 ? Math.min(1, m.ups / before.ups) : null;
        m.series.push({ cpu: share, w: null, mem: ok(m.ua) && navigator.deviceMemory ? m.ua / (navigator.deviceMemory * 1073741824) : null });
        if (m.series.length > 240) m.series.shift();
      }
    }
    function tick() {
      clientTick();
      return sample().then(function (d) {
        if (!m.running || !d) { draw(); return; }
        if (!m.first) m.first = d;
        if (m.prev) {
          var dt = (d.at - m.prev.at) / 1000, a = threads(m.prev), b = threads(d), best = null, bestD = -1;
          if (!m.tid) {   // the work: the DedicatedWorker thread that works hardest once it has started
            Object.keys(b).forEach(function (t) { if (a[t]) { var x = b[t].ticks - a[t].ticks; if (x > bestD) { bestD = x; best = t; } } });
            if (best && bestD > 0) m.tid = best;
          }
          if (m.tid && b[m.tid]) m.pid = b[m.tid].pid;
          var mine = !m.tid ? [] : all ? Object.keys(b).filter(function (t) { return b[t].pid === m.pid && a[t]; }) : (a[m.tid] && b[m.tid] ? [m.tid] : []);
          var used = 0, busy = 0;
          mine.forEach(function (t) { var x = (b[t].ticks - a[t].ticks) / d.clk; used += x; if (x > 0) busy++; });
          if (m.tid) { m.work += used; m.rate = dt > 0 ? used / dt : m.rate; m.busy = busy; m.share = busy && ok(m.rate) ? Math.min(1, m.rate / busy) : 0; }
          var busyTicks = null;
          if (m.prev.cpu && d.cpu) { var tot = d.cpu.total - m.prev.cpu.total; busyTicks = tot - (d.cpu.idle - m.prev.cpu.idle); m.machineCpu = tot > 0 ? busyTicks / tot : null; }
          var pj = rapl(m.prev, d, 'package'), cj = rapl(m.prev, d, 'cores');
          m.watts = ok(pj) && dt > 0 ? pj / dt : null; m.coreWatts = ok(cj) && dt > 0 ? cj / dt : null;
          m.joules = rapl(m.first, d, 'package');
          // the work's share of the chip's power, attributed by CPU time: its threads' ticks over all CPUs' busy ticks
          // in the same interval. An attribution, not a reading: the chip has one counter for everything on it.
          if (m.tid && ok(busyTicks) && busyTicks > 0) {
            m.powerShare = Math.min(1, used * d.clk / busyTicks);
            if (ok(pj)) { m.attribJ = (m.attribJ || 0) + m.powerShare * pj; m.attribW = dt > 0 ? m.powerShare * pj / dt : null; }
          }
          m.others = (d.rapl.domains || []).filter(function (x) { return !/^(package-\d+|core)$/.test(x.name); }).map(function (x) {
            var y = (m.prev.rapl.domains || []).filter(function (p) { return p.id === x.id; })[0];
            var j = y && ok(x.uj) && ok(y.uj) ? (x.uj - y.uj < 0 && ok(x.range) ? x.uj - y.uj + x.range : x.uj - y.uj) / 1e6 : null;
            return { name: x.name, w: ok(j) && dt > 0 ? j / dt : null };
          });
          var pp = m.prev.procs ? procOf(m.prev, m.pid) : null, np = m.pid ? procOf(d, m.pid) : null;
          m.ctxRate = pp && np && dt > 0 ? (np.ctx - pp.ctx) / dt : null;
          m.psi = {};
          ['cpu', 'memory', 'io'].forEach(function (k) {
            var a0 = m.prev.pressure && m.prev.pressure[k], a1 = d.pressure && d.pressure[k];
            m.psi[k] = a0 && a1 && ok(a1.someUs) && ok(a0.someUs) && dt > 0 ? Math.min(1, (a1.someUs - a0.someUs) / 1e6 / dt) : null;   // the share of this interval some task stalled
          });
          m.series.push({ cpu: m.share, w: m.watts, mem: ok(d.mem.total) ? 1 - d.mem.available / d.mem.total : null });
          if (m.series.length > 240) m.series.shift();
        }
        m.thisProc = m.pid ? procOf(d, m.pid) : null;
        if (m.thisProc) m.peakRss = Math.max(m.peakRss || 0, m.thisProc.rss);
        if (ok(d.mem.available)) { m.minAvail = m.minAvail === null ? d.mem.available : Math.min(m.minAvail, d.mem.available); m.peakUsed = d.mem.total - m.minAvail; }
        if (ok(d.mem.swapTotal)) m.swapPeak = Math.max(m.swapPeak || 0, d.mem.swapTotal - d.mem.swapFree);
        m.prev = d; m.last = d;
        draw();
      });
    }
    var timer = setInterval(tick, 1000); tick();   // a /__diag reading costs the server about 30 ms: once a second
    var lastF = performance.now();
    function frame(now) {
      if (!m.running) return;
      var dt = (now - lastF) / 1000; lastF = now;
      var rate = probe === true ? (ok(m.share) ? m.share : 0)   // each working thread's share of its core
        : unit && m.units && ok(m.ups) && before && ok(before.ups) && before.ups > 0 ? Math.max(0.05, Math.min(2, m.ups / before.ups))   // the pace against the last run's
        : 1;                                                    // a steady pace
      m.pos = (m.pos + dt * rate / PERIOD) % 1;
      stripe.style.left = (m.pos * 128 - 28).toFixed(2) + '%';
      var done = probe === true && before && ok(before.cpu_s) && before.measured ? m.work / before.cpu_s
        : unit && ok(opts.total) && opts.total > 0 ? m.units / opts.total
        : before ? (now - m.t0) / 1000 / before.wall_s : 0;
      fill.style.width = (Math.min(0.99, done) * 100).toFixed(1) + '%';
      bar.setAttribute('aria-valuenow', Math.round(Math.min(0.99, done) * 100));
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    return {
      node: node,
      units: function (n) {
        if (!m.running) return;
        var t = performance.now(); m.units += (n === undefined ? 1 : n);
        if (m.firstUnitAt === null) m.firstUnitAt = t;
        m.pace.push({ t: t, n: m.units });
      },
      stop: function (extra) {
        if (!m.running) return m.summary;
        clientTick();
        m.running = false; clearInterval(timer); bar.remove(); runs.splice(runs.indexOf(m), 1);
        var wall = (performance.now() - m.t0) / 1000, w = (extra && extra.wasmBytes) || wasmNow(), bEnd = batt();
        var unitSecs = m.firstUnitAt !== null ? (performance.now() - m.firstUnitAt) / 1000 : null;
        var s = { noun: noun, wall_s: wall, cpu_s: probe === true && m.tid ? m.work : null, joules: m.joules, watts: ok(m.joules) && wall > 0 ? m.joules / wall : null,
                  peakRss: m.peakRss, peakUsed: m.peakUsed, swapPeak: m.swapPeak, attribJ: ok(m.attribJ) ? m.attribJ : null,
                  shareOfEnergy: ok(m.attribJ) && ok(m.joules) && m.joules > 0 ? m.attribJ / m.joules : null, wasm: ok(w) ? Math.max(w, m.wasmPeak || 0) : m.wasmPeak, measured: probe === true,
                  client: { pageMemPeak: m.uaPeak, heap: performance.memory ? performance.memory.usedJSHeapSize : null, pressure: shares(m.ptime), pressureText: pressureText(m.ptime),
                            longMs: longTasks ? m.longMs : null, longN: longTasks ? m.longN : null,
                            battery: m.battStart && bEnd ? { from: m.battStart.level, to: bEnd.level, charging: bEnd.charging } : null,
                            unit: unit, units: m.units, ups: unit && m.units > 1 && unitSecs > 0 ? (m.units - 1) / unitSecs : null } };
        remember(key, { cpu_s: s.cpu_s !== null ? s.cpu_s : wall, measured: s.cpu_s !== null, wall_s: wall, joules: s.joules, ups: s.client.ups !== null ? s.client.ups : before && before.ups, at: Date.now() });
        draw(); m.summary = s;
        return s;
      }
    };
  }
  /** The page's own readings of a finished run, as one line (also on a host with no /__diag). */
  function clientLine(s) {
    var c = s && s.client; if (!c) return null;
    var parts = [];
    if (ok(c.pageMemPeak)) parts.push('page memory peak ' + mb(c.pageMemPeak) + ' (workers included)');
    if (ok(s.wasm)) parts.push(s.noun + ' WebAssembly ' + mb(s.wasm));
    if (c.pressureText) parts.push('CPU pressure ' + c.pressureText);
    if (ok(c.longMs)) parts.push(c.longN ? 'main thread blocked ' + Math.round(c.longMs) + ' ms' : 'main thread never blocked');
    if (c.battery) parts.push('battery ' + Math.round(c.battery.from * 100) + ' % → ' + Math.round(c.battery.to * 100) + ' %' + (c.battery.charging ? ', charging' : ''));
    return parts.length ? parts.join(' · ') : null;
  }
  /** The log lines for a finished run, in the log's own voice. */
  function lines(s) {
    if (!s) return [];
    var out = ['measured: ' + secs(s.wall_s) + (s.cpu_s !== null ? ' · the ' + s.noun + ' ' + s.cpu_s.toFixed(1) + ' CPU-s (' + Math.round(100 * s.cpu_s / s.wall_s) + ' % of one core)' : '') +
      (s.client && ok(s.client.ups) ? ' · ' + s.client.ups.toFixed(2) + ' ' + s.client.unit + '/s' : '')];
    if (s.measured) out.push('memory: page process peak ' + mb(s.peakRss) + ' · machine peak ' + mb(s.peakUsed) + ' used' + (s.swapPeak ? ' · swap ' + mb(s.swapPeak) : ''));
    var c = clientLine(s); if (c) out.push('in this browser: ' + c);
    if (s.measured) out.push('energy: processor chip ' + joules(s.joules) + (ok(s.watts) ? ', ' + s.watts.toFixed(1) + ' W on average' : '') + ' (the whole chip)' +
      (ok(s.attribJ) ? ' · the ' + s.noun + '\'s share ' + joules(s.attribJ) + (ok(s.shareOfEnergy) ? ', ' + Math.round(100 * s.shareOfEnergy) + ' %' : '') + ' (attributed by CPU time)' : ''));
    else out.push('energy: not measured (a page cannot read electricity; a local server with /__diag can)');
    return out;
  }
  g.DVMeter = { start: start, lines: lines, clientLine: clientLine, joules: joules, mb: mb };
})(typeof window !== 'undefined' ? window : globalThis);
