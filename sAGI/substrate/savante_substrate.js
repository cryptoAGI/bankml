// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * bkSubstrate: the DeltaVerse substrate under Savante's page, driven by what bankML is doing.
 *
 * The layout is the deltaverse.pythai.net landing page's: a GROUND (the DELTAVERSE triangulation) that is
 * always there, and one LAYER above it chosen from the same `⟁ layers` emergent menu, whose first item
 * is 'none' (ground only) and stays the default. A second menu, `◳ substrate`, chooses where it shows:
 * banner (behind the page header), backdrop (behind the whole page) or off.
 *
 * Light and action (what the ground hears, as the four bands of a FrequencySource):
 *   bass     the question: swells when a prompt is sent, holds while the first token is awaited
 *   lowMid   the decode: characters per second arriving in the chat
 *   highMid  Savante's voice: the level of window.bkAnalyser while window.bkPlaying
 *   treble   the receipt: a flash when an answer's receipt arrives. A receipt whose answer sha256
 *            does NOT match the text received is an alarm: shimmer on, a long pulse, the banner edge red.
 * The token rate also sets `dv:pace` (0.7 idle .. 1.9 streaming), which the ground and half-sweep follow.
 *
 * Nothing in Savante's page has to call this: it watches the chat (#bk-chat) for prompts, tokens and
 * receipt lines. A page that knows more can say so: bkSubstrate.signal('prompt' | 'tokens' {n} |
 * 'receipt' {ok} | 'state' {running, serve}).
 *
 *   bkSubstrate.boot({ manifest, host: '#bk-head' })   // manifest = SUBSTRATE.json, embedded by substrate.py
 */
(function (global) {
  'use strict';
  if (global.bkSubstrate) return;
  var doc = global.document, KEY = 'bankml_substrate';
  var MODES = [{ id: 'banner', label: 'banner' }, { id: 'backdrop', label: 'backdrop' }, { id: 'off', label: 'off' }];
  function clamp01(x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
  function now() { return (global.performance && performance.now()) || Date.now(); }
  function fire(name, detail) { try { doc.dispatchEvent(new CustomEvent(name, { detail: detail })); } catch (e) {} }

  // ── the inference signal, FrequencySource-shaped (update / bands / energy) ──────────────────────
  function InferenceSource() {
    this.ambient = global.FrequencySource ? new global.FrequencySource({ gain: 0.35 }) : null;
    this.q = 0; this.wait = false; this.rate = 0; this.chars = 0; this.voice = 0; this.flash = 0; this.alarm = 0;
    this._b = [0, 0, 0, 0]; this._e = 0; this._t = now(); this._buf = null;
  }
  InferenceSource.prototype.prompt = function () { this.q = 1; this.wait = true; this.chars = 0; };
  InferenceSource.prototype.tokens = function (n) { this.chars += n; this.wait = false; };
  InferenceSource.prototype.receipt = function (ok) { this.flash = 1; this.wait = false; if (ok === false) this.alarm = 1; };
  // idempotent per instant: the ground calls update(dt) every frame and the adapter ticks it too
  InferenceSource.prototype.update = function () {
    var t = now(), dt = Math.min(0.5, (t - this._t) / 1000); if (dt <= 0) return; this._t = t;
    this.rate += ((this.chars / dt) - this.rate) * Math.min(1, dt * 3); this.chars = 0;   // chars/s, eased
    this.q = this.wait ? Math.max(this.q * Math.exp(-dt / 6), 0.55) : this.q * Math.exp(-dt / 1.6);
    this.flash *= Math.exp(-dt / (this.alarm > 0.05 ? 1.8 : 0.5)); this.alarm *= Math.exp(-dt / 4);
    var a = global.bkAnalyser, lvl = 0;
    if (a && global.bkPlaying) {
      if (!this._buf || this._buf.length !== a.fftSize) this._buf = new Float32Array(a.fftSize);
      try { a.getFloatTimeDomainData(this._buf); var s = 0; for (var i = 0; i < this._buf.length; i += 4) s += this._buf[i] * this._buf[i]; lvl = Math.sqrt(s / (this._buf.length / 4)); } catch (e) {}
    }
    this.voice += (clamp01(lvl * 5) - this.voice) * Math.min(1, dt * 8);
    var amb = [0, 0, 0, 0], ae = 0;
    if (this.ambient) { this.ambient.update(dt); amb = this.ambient.bands(); ae = this.ambient.energy(); }
    var live = [clamp01(this.q), clamp01(this.rate / 60), this.voice, clamp01(this.flash)];
    for (var k = 0; k < 4; k++) this._b[k] = Math.max(live[k], amb[k] * 0.4);
    this._e = clamp01(0.35 * this._b[0] + 0.35 * this._b[1] + 0.2 * this._b[2] + 0.1 * this._b[3] + ae * 0.15);
  };
  InferenceSource.prototype.bands = function () { return this._b; };
  InferenceSource.prototype.energy = function () { return this._e; };
  InferenceSource.prototype.mode = function () { return 'bankml'; };
  InferenceSource.prototype.busy = function () { return this.wait || this.rate > 2; };

  // ── the chat watcher: prompts, tokens and receipts from Savante's page, without its help ────────
  var RECEIPT = /answer sha256 ([0-9a-f]{12})…\s*(✓|\(≠)/;
  function ChatWatch(sel, api) { this.sel = sel; this.api = api; this.el = null; this.mo = null; this.users = -1; this.len = 0; this.idle = 0; this.seen = ''; }
  ChatWatch.prototype._msgs = function (who) { return this.el.querySelectorAll('[data-testid="' + who + '"], .message.' + who); };
  ChatWatch.prototype.attach = function () {
    var el = doc.querySelector(this.sel); if (!el || el === this.el) return;
    if (this.mo) this.mo.disconnect();
    var s = this; this.el = el; this.users = this._msgs('user').length;
    var b = this._msgs('bot'); this.len = b.length ? b[b.length - 1].textContent.length : 0;
    var m = b.length && RECEIPT.exec(b[b.length - 1].textContent); this.seen = m ? m[1] : '';
    this.mo = new MutationObserver(function () { s._change(); });
    this.mo.observe(el, { childList: true, subtree: true, characterData: true });
  };
  ChatWatch.prototype._change = function () {
    var u = this._msgs('user').length, b = this._msgs('bot'), s = this;
    if (u > this.users) { this.api.signal('prompt'); this.len = 0; }
    this.users = u;
    var last = b.length ? b[b.length - 1].textContent : '';
    if (last.length > this.len) this.api.signal('tokens', { n: last.length - this.len });
    this.len = last.length;
    clearTimeout(this.idle);
    this.idle = setTimeout(function () {       // a receipt is read once the stream has settled
      var m = RECEIPT.exec(last);
      if (m && m[1] !== s.seen) { s.seen = m[1]; s.api.signal('receipt', { ok: m[2] === '✓', sha: m[1] }); }
    }, 900);
  };
  ChatWatch.prototype.detach = function () { if (this.mo) this.mo.disconnect(); this.mo = null; this.el = null; };

  // ── the layer ──────────────────────────────────────────────────────────────────────────────
  var CSS = [
    '.bks-cv{position:absolute;inset:0;width:100%;height:100%;display:block;pointer-events:none;border-radius:inherit}',
    '.bks-host{position:relative;overflow:hidden;min-height:150px}',
    '.bks-host>*:not(.bks-cv){position:relative;z-index:2}',
    '.bks-host .bks-ground{z-index:0}.bks-host .bks-layer{z-index:1;opacity:0;transition:opacity .9s ease}',
    '.bks-host.bks-alarm{box-shadow:inset 0 0 0 2px #ef4444}',
    'body.bks-backdrop .bks-cv{position:fixed}body.bks-backdrop .bks-ground{z-index:-2;opacity:.8}body.bks-backdrop .bks-layer{z-index:-1}',
    'body.bks-backdrop gradio-app,body.bks-backdrop .gradio-container,body.bks-backdrop main{background:transparent!important}',
    'body.bks-backdrop{background:#0b1220}',
    'body.bks-backdrop.bks-alarm{box-shadow:inset 0 0 0 3px #ef4444}',
    '@media (prefers-reduced-motion: reduce){.bks-host .bks-layer{transition:none}}'
  ].join('\n');

  var api = {
    version: '1.0.0', source: null, ground: null, layer: null, manifest: null,
    S: { layer: 'none', mode: 'banner' },
    boot: function (o) {
      o = o || {};
      if (this.manifest) return this;
      this.manifest = o.manifest; if (!this.manifest) return this;
      this.key = o.key || KEY; this.yields = !!o.yields; this.onMode = o.onMode || null;
      if (o.key) this.S = { layer: this.manifest.default_layer || 'none', mode: o.mode || 'banner' };   // a page with its own key has its own defaults
      try { Object.assign(this.S, JSON.parse(localStorage.getItem(this.key) || '{}')); } catch (e) {}
      if (!this._layerDef(this.S.layer)) this.S.layer = 'none';
      this.hostSel = o.host || '#bk-head';
      this.source = new InferenceSource(); this._here = now(); this.engineCpu = 0;
      if (this.yields) ['pointermove', 'keydown', 'touchstart'].forEach(function (e) { global.addEventListener(e, function () { api._here = now(); }, { passive: true }); });
      if (!doc.getElementById('bks-css')) { var st = doc.createElement('style'); st.id = 'bks-css'; st.textContent = CSS; doc.head.appendChild(st); }
      this.cvG = doc.createElement('canvas'); this.cvG.className = 'bks-cv bks-ground'; this.cvG.setAttribute('aria-hidden', 'true');
      this.cvL = doc.createElement('canvas'); this.cvL.className = 'bks-cv bks-layer'; this.cvL.setAttribute('aria-hidden', 'true');
      if (o.chat !== false) this.watch = new ChatWatch(o.chat || '#bk-chat', this);
      var s = this, pace = 1;
      this._tick = setInterval(function () {             // the host can be re-rendered by Gradio: re-find it
        if (s.S.mode === 'banner' && !(s.host && s.host.isConnected)) s.setMode('banner');
        if (s.watch) s.watch.attach();
        if (s.yields) s._yield();
        s.source.update();
        var p = Math.round((0.7 + 1.2 * clamp01(s.source.rate / 60) + 0.4 * s.source.q) * 10) / 10;
        if (p !== pace) { pace = p; fire('dv:pace', { value: p }); }
      }, 250);
      this.setMode(this.S.mode);
      this._menus();            // a menu selects its current item on mount: the guards below make that a no-op
      return this;
    },
    // the engine runs on this CPU: a page that yields holds its ground still while the engine works (for this page or
    // any other: its measured CPU share says so), and when nobody has moved here for 21 s. Paused, not stopped: a
    // restart would replay the ground's opening.
    _yield: function () {
      var g = this.ground, still = !!(this.source.wait || this.source.busyAnswer || this.engineCpu > 50 || now() - this._here > 21000);
      if (!g || still === this._held) return; this._held = still;
      if (still) { cancelAnimationFrame(g._raf); g._raf = 0; }
      else if (!g.reduceMotion && !g._raf) { g._last = 0; g._raf = requestAnimationFrame(function (n) { g._draw(n); }); }
    },
    _save: function () { try { localStorage.setItem(this.key || KEY, JSON.stringify(this.S)); } catch (e) {} },
    _layerDef: function (id) { var L = (this.manifest && this.manifest.layers) || []; for (var i = 0; i < L.length; i++) if (L[i].id === id) return L[i]; return null; },
    _make: function (def, cv) {
      var M = def && def.global && global[def.global]; if (!M || !M.Field) return null;
      var o = Object.assign({}, def.opts || {});
      if (def === this.manifest.ground && this.S.mode === 'banner' && o.scale) o.scale *= 0.75;   // the word fits a slim banner
      var f = new M.Field(cv, o);
      if (def.freq && f.attachFrequency) f.attachFrequency(this.source);
      return f;
    },
    _menus: function () {
      var E = global.DVEmergentMenu, s = this; if (!E) return;
      // the landing's chooser, item for item: 'none' first, and the default
      this.mLayers = E.mount({ id: 'bks-layers', anchor: 'bottom-left', label: '⟁ layers', selected: this.S.layer,
        items: this.manifest.layers.map(function (l) { return { id: l.id, label: l.label }; }),
        onSelect: function (it) { s.setLayer(it.id); } });
      this.mMode = E.mount({ id: 'bks-mode', anchor: 'left', label: '◳ substrate', selected: this.S.mode,
        items: MODES, onSelect: function (it) { s.setMode(it.id); } });
    },
    setMode: function (m) {
      if (m === this._on && (m === 'off' || (this.host && this.host.isConnected))) return this;
      this.S.mode = m; this._on = m; this._save();
      this._unmount();
      doc.body.classList.toggle('bks-backdrop', m === 'backdrop');
      if (this.onMode) this.onMode(m);
      if (m === 'off') return this;
      var host = m === 'backdrop' ? doc.body : doc.querySelector(this.hostSel);
      if (!host) { this.host = null; return this; }               // not rendered yet: the tick retries
      this.host = host;
      if (m === 'banner') host.classList.add('bks-host');
      host.insertBefore(this.cvL, host.firstChild); host.insertBefore(this.cvG, host.firstChild);
      try { this.ground = this._make(this.manifest.ground, this.cvG); if (this.ground) this.ground.start(); } catch (e) { console.warn('bkSubstrate ground', e); }
      this.setLayer(this.S.layer);
      return this;
    },
    setLayer: function (id) {
      if (id === this._lon && this.host && this.host.isConnected && this.S.mode !== 'off') return this;
      this._lon = this._layerDef(id) ? id : 'none';
      if (this.layer) { try { this.layer.stop(); } catch (e) {} this.layer = null; }
      this.cvL.style.opacity = '0'; this.S.layer = this._layerDef(id) ? id : 'none'; this._save();
      if (this.S.mode !== 'off' && this.host) {
        try { this.layer = this._make(this._layerDef(this.S.layer), this.cvL); if (this.layer) { this.layer.start(); this.cvL.style.opacity = '1'; } } catch (e) { console.warn('bkSubstrate layer', e); }
      }
      fire('dv:layer', { id: this.S.layer });
      return this;
    },
    _unmount: function () {
      [this.ground, this.layer].forEach(function (f) { if (f) try { f.stop(); } catch (e) {} });
      this.ground = this.layer = null; this._lon = null; this._held = false;
      [this.cvG, this.cvL].forEach(function (c) { if (c && c.parentNode) c.parentNode.removeChild(c); });
      if (this.host) this.host.classList.remove('bks-host', 'bks-alarm');
    },
    signal: function (kind, d) {
      d = d || {}; var src = this.source; if (!src) return this;
      if (kind === 'engine') { this.engineCpu = +d.cpu || 0; return this; }
      if (kind === 'prompt') { src.prompt(); src.busyAnswer = true; }
      else if (kind === 'end') { src.wait = false; src.busyAnswer = false; }
      else if (kind === 'tokens') { src.tokens(d.n || 1); if (this.ground && this.ground.charge) this.ground.charge((this._ci = ((this._ci || 0) + 1) % 10), 0.6); }
      else if (kind === 'receipt') {
        src.receipt(d.ok); src.busyAnswer = false;
        if (this.ground && this.ground.pulse) this.ground.pulse(d.ok === false ? 4 : 2);
        if (d.ok === false) {
          var el = this.S.mode === 'backdrop' ? doc.body : this.host;
          fire('dv:shimmer', { on: true });
          if (el) el.classList.add('bks-alarm');
          setTimeout(function () { fire('dv:shimmer', { on: false }); if (el) el.classList.remove('bks-alarm'); }, 6000);
        }
      } else if (kind === 'state') {          // the LAN page: a gate run is a long prefill; a serve that fails is an alarm
        if (d.running && !src.wait) src.prompt(); else if (!d.running) src.wait = false;
        if (d.serve === false && this._serve !== false) this.signal('receipt', { ok: false });
        this._serve = d.serve;
      }
      return this;
    },
    destroy: function () {
      clearInterval(this._tick); this._unmount(); if (this.watch) this.watch.detach();
      if (this.mLayers) this.mLayers.destroy(); if (this.mMode) this.mMode.destroy();
      doc.body.classList.remove('bks-backdrop'); this.manifest = null;
    }
  };
  api.InferenceSource = InferenceSource;
  global.bkSubstrate = api;
})(typeof window !== 'undefined' ? window : this);
