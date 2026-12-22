// SPDX-License-Identifier: MIT OR Apache-2.0
// meter.js: what work in a page's Web Worker costs this machine, measured while it runs. bankML's joule meter
// (bankML/sys.rs, bankML/status.js), brought to the page and taken one step further: it reads the worker's own threads.
//
// ONE FILE, TWO HOMES, kept byte-identical (licensed as bankML is, so both may carry it):
//   DeltaVerse  contract.deployer/meter.js   the deployer's Compile (solc, one thread)
//   bankml      hf/space/meter.js            browseML's answers (bankML's WebAssembly engine, its threads)
// An advance made in one home is made in the other in the same change; `cmp` the two files to check.
// Its counterpart on the machine is diag.mjs (DeltaVerse scripts/diag.mjs, bankml tools/diag.mjs), also identical.
//
// Where the readings come from:
// · GET /__diag on the local page server (diag.mjs): /proc/stat, /proc/meminfo, the processor's RAPL energy counters,
//   the battery, and the browser's processes with their DedicatedWorker threads. Chromium names a page's Web Worker
//   threads "DedicatedWorker"; the work runs in them, so their CPU time is the work's own, not the browser's.
// · the browser: the page's JavaScript heap (Chromium), the device's memory and logical CPUs as it reports them, and
//   the Compute Pressure API's state where there is one.
// · the worker: its WebAssembly memory (passed to stop()), which only grows, so its size at the end is its peak.
// Nothing is estimated. A reading that cannot be taken says "not measured" and why. The chip's energy is the whole
// processor package, everything on it, as bankML says of its own: not the work alone.
//
// The bar moves with the work: its stripe advances by each working thread's share of its core, so it runs at full
// speed while the work has its cores and slows when the machine starves it (swap, other work). Once the same input
// was measured before, the fill is the CPU time spent over what that run took.
/* global PressureObserver */
(function (g) {
  'use strict';
  var PERIOD = 1.15;                 // seconds for one sweep of the stripe at one full core
  var probe = null;                  // null: not tried; false: no /__diag here; true: answering
  var pressure = null;               // the Compute Pressure state, where the browser has the API
  try {
    if (typeof PressureObserver === 'function') {
      new PressureObserver(function (rs) { if (rs.length) pressure = rs[rs.length - 1].state; }).observe('cpu', { sampleInterval: 1000 }).catch(function () {});
    }
  } catch (e) { /* no permission or no API */ }

  function ok(x) { return typeof x === 'number' && isFinite(x); }
  function mb(n) { return !ok(n) ? 'not measured' : n >= 1073741824 ? (n / 1073741824).toFixed(2) + ' GB' : Math.round(n / 1048576) + ' MB'; }
  function joules(j) { return !ok(j) ? 'not measured' : j >= 3600 ? (j / 3600).toFixed(2) + ' Wh' : j.toFixed(j < 10 ? 2 : j < 100 ? 1 : 0) + ' J'; }
  function pct(x) { return ok(x) ? Math.round(x * 100) + ' %' : 'not measured'; }
  function secs(s) { return s < 60 ? s.toFixed(1) + ' s' : Math.floor(s / 60) + ' min ' + Math.round(s % 60) + ' s'; }
  function mk(tag, cls, text) { var e = document.createElement(tag); if (cls) e.className = cls; if (text !== undefined) e.textContent = text; return e; }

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
   * start({ key, noun, allThreads }): begins measuring. key names the input (the fill compares runs of the same key);
   * noun names the work ('compiler', 'engine'); allThreads sums every DedicatedWorker thread of the page's process
   * (a WebAssembly engine with threads, as browseML's -mt builds), else only the busiest (solc is single-threaded).
   * Returns { node, stop(extra) }: node is one DOM element that keeps itself up to date (move it between redraws,
   * never rebuild it); stop({ wasmBytes }) ends the run and returns its summary.
   */
  function start(opts) {
    var key = opts.key, before = remembered(key), noun = opts.noun || 'compiler', all = !!opts.allThreads;
    var m = { t0: performance.now(), first: null, prev: null, last: null, tid: null, pid: null, work: 0, rate: null, share: null, busy: 0, pos: 0,
              peakRss: null, peakUsed: null, minAvail: null, swapPeak: null, joules: null, series: [], running: true };
    var node = mk('div', 'meter'), bar = mk('div', 'cbar busy meterbar'), fill = mk('b'), stripe = mk('i');
    bar.setAttribute('role', 'progressbar'); bar.setAttribute('aria-label', noun + ' at work');
    bar.append(fill, stripe);
    var grid = mk('dl', 'mgrid'), cv = mk('canvas', 'mspark'), foot = mk('p', 'small muted');
    cv.width = 320; cv.height = 40; cv.setAttribute('aria-hidden', 'true');
    var legend = mk('p', 'small muted mkey', 'lines: the ' + noun + '\'s share of each core it works on · the chip\'s watts (scaled to the highest) · the machine\'s memory in use');
    node.append(bar, grid, cv, legend, foot);

    function row(k, v, cls) { grid.append(mk('dt', '', k), mk('dd', cls || '', v)); }
    function draw() {
      grid.textContent = '';
      row('time', secs((performance.now() - m.t0) / 1000));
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
        if (L.battery && ok(L.battery.watts)) row('whole computer, on battery', L.battery.watts.toFixed(1) + ' W');
      } else if (probe === false) {
        row('machine', 'not measured here: a browser does not tell a page its CPU, memory or power. Served by a local server with /__diag (diag.mjs), this page reads them.', 'muted');
      }
      if (performance.memory) row('page JavaScript heap', mb(performance.memory.usedJSHeapSize));
      if (pressure) row('compute pressure', pressure, pressure === 'serious' || pressure === 'critical' ? 'warn' : '');
      if (navigator.deviceMemory || navigator.hardwareConcurrency) row('device, as the browser reports it', (navigator.hardwareConcurrency ? navigator.hardwareConcurrency + ' logical CPUs' : '') + (navigator.deviceMemory ? ' · about ' + navigator.deviceMemory + ' GB' : ''), 'muted');
      var pace = 'The stripe runs as fast as the ' + noun + ' gets the CPU.';
      foot.textContent = before ? 'The bar fills against the last run of this input: ' + before.cpu_s.toFixed(1) + ' CPU-s in ' + secs(before.wall_s) + (ok(before.joules) ? ', ' + joules(before.joules) : '') + '. ' + pace
        : probe === true ? pace + ' First run of this input: the next one fills against it.'
        : probe === false ? 'Without the machine\'s readings the stripe runs at a steady pace and the fill is by time.' : '';
      spark();
    }
    function spark() {
      var c = cv.getContext && cv.getContext('2d'); if (!c) return;
      var s = m.series, W = cv.width, H = cv.height, css = getComputedStyle(node); c.clearRect(0, 0, W, H);
      if (s.length < 2) return;
      var maxW = Math.max.apply(null, s.map(function (x) { return x.w || 0; }).concat([1]));
      function line(f, color) { c.beginPath(); s.forEach(function (x, i) { var X = i * W / (s.length - 1), Y = H - 2 - f(x) * (H - 4); if (i) c.lineTo(X, Y); else c.moveTo(X, Y); }); c.strokeStyle = color; c.lineWidth = 1.5; c.stroke(); }
      line(function (x) { return x.cpu || 0; }, css.getPropertyValue('--brand').trim() || '#5ad1b3');
      line(function (x) { return (x.w || 0) / maxW; }, css.getPropertyValue('--warn').trim() || '#e8b34b');
      line(function (x) { return x.mem || 0; }, '#8aa0ff');
    }
    function tick() {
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
          if (m.prev.cpu && d.cpu) { var tot = d.cpu.total - m.prev.cpu.total; m.machineCpu = tot > 0 ? 1 - (d.cpu.idle - m.prev.cpu.idle) / tot : null; }
          var pj = rapl(m.prev, d, 'package'), cj = rapl(m.prev, d, 'cores');
          m.watts = ok(pj) && dt > 0 ? pj / dt : null; m.coreWatts = ok(cj) && dt > 0 ? cj / dt : null;
          m.joules = rapl(m.first, d, 'package');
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
    var timer = setInterval(tick, 500); tick();
    var lastF = performance.now();
    function frame(now) {
      if (!m.running) return;
      var dt = (now - lastF) / 1000; lastF = now;
      var rate = probe === true ? (ok(m.share) ? m.share : 0) : 1;   // each working thread's share of its core, or a steady pace
      m.pos = (m.pos + dt * rate / PERIOD) % 1;
      stripe.style.left = (m.pos * 128 - 28).toFixed(2) + '%';
      var done = before ? (probe === true ? m.work / before.cpu_s : (now - m.t0) / 1000 / before.wall_s) : 0;
      fill.style.width = (Math.min(0.99, done) * 100).toFixed(1) + '%';
      bar.setAttribute('aria-valuenow', Math.round(Math.min(0.99, done) * 100));
      requestAnimationFrame(frame);
    }
    requestAnimationFrame(frame);

    return {
      node: node,
      stop: function (extra) {
        if (!m.running) return m.summary;
        m.running = false; clearInterval(timer); bar.remove();
        var wall = (performance.now() - m.t0) / 1000;
        var s = { noun: noun, wall_s: wall, cpu_s: probe === true && m.tid ? m.work : null, joules: m.joules, watts: ok(m.joules) && wall > 0 ? m.joules / wall : null,
                  peakRss: m.peakRss, peakUsed: m.peakUsed, swapPeak: m.swapPeak, wasm: extra && extra.wasmBytes, measured: probe === true };
        if (s.cpu_s !== null || !before) remember(key, { cpu_s: s.cpu_s !== null ? s.cpu_s : wall, wall_s: wall, joules: s.joules, at: Date.now() });
        draw(); m.summary = s;
        return s;
      }
    };
  }
  /** The log lines for a finished run, in the log's own voice. */
  function lines(s) {
    if (!s) return [];
    var out = ['measured: ' + secs(s.wall_s) + (s.cpu_s !== null ? ' · the ' + s.noun + ' ' + s.cpu_s.toFixed(1) + ' CPU-s (' + Math.round(100 * s.cpu_s / s.wall_s) + ' % of one core)' : '')];
    if (s.measured) out.push('memory: page process peak ' + mb(s.peakRss) + ' · machine peak ' + mb(s.peakUsed) + ' used' + (s.swapPeak ? ' · swap ' + mb(s.swapPeak) : '') + (s.wasm ? ' · ' + s.noun + ' WebAssembly ' + mb(s.wasm) : ''));
    else if (s.wasm) out.push('memory: ' + s.noun + ' WebAssembly ' + mb(s.wasm));
    if (s.measured) out.push('energy: processor chip ' + joules(s.joules) + (ok(s.watts) ? ', ' + s.watts.toFixed(1) + ' W on average' : '') + ' (the whole chip, not the ' + s.noun + ' alone)');
    return out;
  }
  g.DVMeter = { start: start, lines: lines, joules: joules, mb: mb };
})(typeof window !== 'undefined' ? window : globalThis);
