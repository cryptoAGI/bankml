// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * bankML.substrate: what bankML is doing, drawn under its own console, in the skin of deltaverse.pythai.net.
 *
 * Nothing here is decoration pretending to be data:
 *   the lattice   256 cells, the bits of the sha256 pin of the model that is answering: + is a one, − is a zero.
 *                 No verified model, no pin: every cell is a 0 dot.
 *   the wave      a question crossing the lattice, for as long as the first token is awaited
 *   the ticks     one per piece of the answer, placed when it arrived; the gaps are the engine's own pace
 *   the seal      64 spokes, the hex digits of the answer's sha256 as THIS page computed it from the text received.
 *                 It closes when the receipt names the same hash. When it does not, it is red and stays open.
 *   the breath    the engine's measured CPU share; still when it was not measured
 *
 * It yields to the engine, which runs on the same CPU: while the engine works the ground stands still, and this layer
 * draws 4 frames a second until the first token, then once for each piece; at rest 5 a second; a hidden page, none.
 *
 * BankMLSubstrate.Field(canvas, opts)  the layer (start / stop / set / signal), the DeltaVerse Field contract
 * BankMLSubstrate.tap(window, sink)    watches the page's own /api/ask stream and /api/state, and changes neither
 * BankMLSubstrate.boot(manifest)       the console: the ground, this layer, the ⟁ and ◳ menus (bkSubstrate)
 */
(function (global) {
  'use strict';
  var PHI = (1 + Math.sqrt(5)) / 2, COLS = 32, ROWS = 8, HEX = /^[0-9a-f]{64}$/;
  function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
  function now() { return (global.performance && global.performance.now()) || Date.now(); }

  /** The pin as 256 cells of +1 / −1, most significant bit first; 256 zeros when there is no pin. */
  function bits(sha) {
    var out = new Int8Array(256);
    if (!HEX.test(sha || '')) return out;
    for (var i = 0; i < 64; i++) { var d = parseInt(sha[i], 16); for (var b = 0; b < 4; b++) out[i * 4 + b] = (d >> (3 - b)) & 1 ? 1 : -1; }
    return out;
  }

  // what is being drawn, kept apart from the canvas so that swapping the layer loses nothing
  var model = { pin: '', cells: bits(''), cpu: null, wait: false, busy: false, asked: 0, ticks: [], seal: '', ok: null, sealed: 0 };
  function signal(kind, d) {
    d = d || {};
    if (kind === 'prompt') { model.wait = model.busy = true; model.asked = now(); model.ticks = []; model.seal = ''; model.ok = null; }
    else if (kind === 'tokens') { model.wait = false; if (model.ticks.length < 4096) model.ticks.push(now()); }
    else if (kind === 'receipt') { model.wait = model.busy = false; model.seal = HEX.test(d.sha || '') ? d.sha : ''; model.ok = !!d.ok; model.sealed = now(); }
    else if (kind === 'end') { model.wait = model.busy = false; }
    else if (kind === 'state') {
      if (d.pin !== model.pin) { model.pin = d.pin || ''; model.cells = bits(model.pin); }
      model.cpu = typeof d.cpu === 'number' ? d.cpu : null;
    }
  }

  function Field(canvas) {
    this.canvas = typeof canvas === 'string' ? global.document.querySelector(canvas) : canvas;
    this.ctx = this.canvas.getContext('2d');
    this.still = !!(global.matchMedia && global.matchMedia('(prefers-reduced-motion: reduce)').matches);
    this._t = 0; this.frames = 0;
  }
  Field.prototype.model = model;
  Field.prototype._resize = function () {
    var d = Math.min(global.devicePixelRatio || 1, 1.5), w = this.canvas.clientWidth || global.innerWidth, h = this.canvas.clientHeight || global.innerHeight;
    if (this.canvas.width !== Math.round(w * d) || this.canvas.height !== Math.round(h * d)) { this.canvas.width = Math.round(w * d); this.canvas.height = Math.round(h * d); }
    this.W = w; this.H = h; this.d = d;
  };
  Field.prototype.draw = function (t) {
    this._resize(); this.frames++;
    var c = this.ctx, W = this.W, H = this.H, m = model, light = global.document.documentElement.dataset.theme === 'light';
    var CY = light ? '8,120,140' : '34,211,238', VI = light ? '110,44,170' : '157,78,221', AM = light ? '160,90,0' : '255,176,84', RED = '239,68,68';
    c.setTransform(this.d, 0, 0, this.d, 0, 0); c.clearRect(0, 0, W, H);
    var slim = H < 260, top = slim ? 0 : 66, gx = W / COLS, gy = (H - top) / ROWS, s = Math.max(3, Math.min(gx, gy) * (slim ? 0.2 : 0.11));
    var rest = !m.busy, breath = m.cpu == null || this.still ? 0 : clamp01(m.cpu / 100) * 0.05 * (1 + Math.sin(t / 1000 * 2 * Math.PI / 10 / PHI));
    // the wave: one crossing every φ² seconds while the first token is awaited
    var front = m.wait && !this.still ? ((t - m.asked) / 1000 / (PHI * PHI)) % 1 * 1.3 - 0.15 : -9;
    c.lineWidth = slim ? 1 : 1.5; c.lineCap = 'round';
    for (var i = 0; i < 256; i++) {
      var x = (i % COLS + 0.5) * gx, y = top + (Math.floor(i / COLS) + 0.5) * gy, v = m.cells[i];
      var k = Math.abs((i % COLS + 0.5) / COLS + (Math.floor(i / COLS) / ROWS - 0.5) * 0.12 - front), lit = k < 0.1 ? 1 - k / 0.1 : 0;
      // the reading column keeps its contrast: the lattice is quieter behind text
      var quiet = !slim && Math.abs(x - W / 2) < 390 ? 0.4 : 1;
      var a = ((light ? 0.2 : 0.17) + breath + lit * 0.6) * quiet;
      c.strokeStyle = c.fillStyle = 'rgba(' + (v > 0 ? CY : v < 0 ? VI : AM) + ',' + a.toFixed(3) + ')';
      c.beginPath();
      if (!v) { c.arc(x, y, 1.2, 0, 6.2832); c.fill(); continue; }
      c.moveTo(x - s, y); c.lineTo(x + s, y); if (v > 0) { c.moveTo(x, y - s); c.lineTo(x, y + s); }
      c.stroke();
    }
    this._ticks(c, t, W, slim ? H - 9 : top + 10, CY, AM);
    this._seal(c, t, W, H, top, slim, CY, VI, RED);
    return rest;
  };
  // the answer's timeline: the last 21 seconds of pieces (a Fibonacci number, as the skin's spacing is)
  Field.prototype._ticks = function (c, t, W, y, CY, AM) {
    var k = model.ticks, n = k.length; if (!n) return;
    var end = model.busy ? t : k[n - 1] + 400, span = 21000, from = Math.max(model.asked, end - span), L = W * 0.06, R = W * 0.94;
    c.strokeStyle = 'rgba(' + CY + ',.8)'; c.lineWidth = 1.5; c.beginPath();
    for (var i = n - 1; i >= 0 && k[i] >= from; i--) { var x = L + (k[i] - from) / span * (R - L); c.moveTo(x, y - 4); c.lineTo(x, y + 4); }
    c.stroke();
    if (model.asked >= from) { c.strokeStyle = 'rgba(' + AM + ',.9)'; c.beginPath(); c.moveTo(L, y - 7); c.lineTo(L, y + 7); c.stroke(); }  // the question
  };
  Field.prototype._seal = function (c, t, W, H, top, slim, CY, VI, RED) {
    var sha = model.seal; if (!sha) return;
    var r = slim ? Math.min(26, H * 0.3) : Math.min(62, Math.max(26, (W - 800) / 8)), x = W - r * 1.9, y = slim ? H / 2 : top + r * 2.1;
    var p = this.still ? 1 : clamp01((t - model.sealed) / 1618), ok = model.ok, n = Math.ceil(64 * p);
    for (var i = 0; i < n; i++) {
      var a = i / 64 * 2 * Math.PI - Math.PI / 2, v = parseInt(sha[i], 16) / 15;
      c.strokeStyle = 'rgba(' + (ok ? (i % 2 ? VI : CY) : RED) + ',.85)'; c.lineWidth = slim ? 1 : 1.6;
      c.beginPath(); c.moveTo(x + Math.cos(a) * r * 0.5, y + Math.sin(a) * r * 0.5);
      c.lineTo(x + Math.cos(a) * r * (0.56 + 0.44 * v), y + Math.sin(a) * r * (0.56 + 0.44 * v)); c.stroke();
    }
    c.strokeStyle = 'rgba(' + (ok ? CY : RED) + ',.9)'; c.lineWidth = 1.5; c.beginPath();
    c.arc(x, y, r * 0.42, -Math.PI / 2, -Math.PI / 2 + 2 * Math.PI * (ok ? p : p * 0.72)); c.stroke();      // only a matching receipt closes it
  };
  Field.prototype.start = function () {
    var f = this, doc = global.document; this.stop();
    if (this.still) { this.draw(now()); }                      // reduced motion: redrawn when something happens, never animated
    this._timer = setInterval(function () {                    // a timer, not every display frame: the engine needs the CPU
      if (doc.hidden) return;
      var t = now(), sealing = model.seal && t - model.sealed < 1800;
      var works = model.busy || model.cpu > 50, key = [model.ticks.length, model.seal, model.ok, model.pin, model.wait, doc.documentElement.dataset.theme, global.innerWidth, global.innerHeight].join();
      var gap = sealing ? 100 : model.wait ? 250 : works || f.still ? Infinity : 200;   // Infinity: only when something changed
      if (key !== f._key || t - f._t >= gap - 5) { f._key = key; f._t = t; f.draw(t); }
    }, 100);
    return this;
  };
  Field.prototype.stop = function () { clearInterval(this._timer); this._timer = 0; return this; };

  // ── the page's own traffic, observed ───────────────────────────────────────────────────────────
  function sha256hex(w, text) {
    return w.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)).then(function (h) {
      return Array.from(new Uint8Array(h), function (b) { return b.toString(16).padStart(2, '0'); }).join('');
    });
  }
  /** One answer's NDJSON, as the page reads it: pieces, then the receipt, checked here against the text received. */
  function reader(w, sink) {
    var dec = new TextDecoder(), buf = '', text = '', over = false;
    function line(l) {
      if (!l.trim()) return; var d; try { d = JSON.parse(l); } catch (e) { return; }
      if (d.piece) { text += d.piece; sink('tokens', { n: d.piece.length }); }
      if (d.done || d.error || d.receipt) {
        over = true;
        if (d.receipt && !d.error) sha256hex(w, text).then(function (h) { sink('receipt', { ok: h === d.receipt.response_sha256, sha: h }); }, function () { sink('end'); });
        else sink('end');
      }
    }
    return {
      chunk: function (u8) { buf += dec.decode(u8, { stream: true }); var i; while ((i = buf.indexOf('\n')) >= 0) { line(buf.slice(0, i)); buf = buf.slice(i + 1); } },
      end: function () { line(buf + dec.decode()); buf = ''; if (!over) { over = true; sink('end'); } }
    };
  }
  function tap(w, sink) {
    var real = w.fetch; if (!real || real.bkTap) return;
    var f = function (input, init) {
      var url = typeof input === 'string' ? input : (input && (input.url || String(input))) || '', p = real.apply(w, arguments), path = url.replace(/^https?:\/\/[^/]+/, '').split('?')[0];
      if (path === '/api/state') {
        p.then(function (r) { return r.ok ? r.clone().json() : null; }).then(function (s) {
          var self = (s && s.serve && s.self) || {}; sink('state', { pin: self.model_sha256 || '', cpu: self.cpu_percent });
        }).catch(function () { sink('state', { pin: '', cpu: null }); });
        return p;
      }
      if (path !== '/api/ask') return p;
      sink('prompt');
      return p.then(function (r) {
        if (!r.ok || !r.body || !w.ReadableStream) { sink('end'); return r; }
        // the same bytes pass through, so a page that cancels its answer still cancels the engine's
        var rd = r.body.getReader(), see = reader(w, sink);
        var body = new w.ReadableStream({
          pull: function (ctl) {
            return rd.read().then(function (x) {
              if (x.done) { try { see.end(); } catch (e) {} ctl.close(); return; }
              try { see.chunk(x.value); } catch (e) {}
              ctl.enqueue(x.value);
            }, function (e) { sink('end'); ctl.error(e); });
          },
          cancel: function (why) { sink('end'); return rd.cancel(why); }
        });
        return new w.Response(body, { status: r.status, statusText: r.statusText, headers: r.headers });
      }, function (e) { sink('end'); throw e; });
    };
    f.bkTap = true; w.fetch = f;
  }

  function boot(manifest) {
    var bk = global.bkSubstrate, root = global.document.documentElement; if (!bk || !manifest) return;
    bk.boot({ manifest: manifest, host: manifest.banner || 'header.bar', chat: false, key: manifest.key, mode: manifest.default_mode, yields: true,
              onMode: function (m) { if (m === 'off') delete root.dataset.skin; else root.dataset.skin = manifest.skin.name; } });
    tap(global, function (kind, d) { signal(kind, d); if (kind === 'state') bk.signal('engine', d); else bk.signal(kind, d); });
  }

  var api = { version: '1.0.0', Field: Field, bits: bits, model: model, signal: signal, reader: reader, tap: tap, boot: boot };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  global.BankMLSubstrate = api;
})(typeof window !== 'undefined' ? window : globalThis);
