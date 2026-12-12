/*!
 * DeltaVerse nGn — half sweep (the screen cut in two, and the light that crosses it).
 *
 * The frame is divided on both meridians at once — a vertical cut and a horizontal cut, four halves
 * sharing two lines. Light then crosses those halves in the only two ways a divided thing can be
 * crossed: CONVERGENT, where the bands begin at the outer extremes and travel inward until they meet
 * on the meridian, and DIVERGENT, where they begin on the meridian and travel out until they leave.
 * Both directions run on both axes, so at any moment the screen is being read inward on one axis and
 * outward on the other, and the two phases trade places.
 *
 * Each band leads with a THICK border and trails a thin one: the leading edge is the event, the trailing
 * edge is the memory of it. The thick edge carries most of the light, so a sweep reads as a rule being
 * drawn across the frame rather than as a gradient sliding over it.
 *
 * SPONTANEOUS BORDERS. Between sweeps, single rules appear unbidden at positions chosen on the golden
 * ratio of the frame — not at random, and not on a grid. They hold, thicken, and go. They are the
 * substrate asserting the division on its own account, without a sweep to justify it.
 *
 * Light  : thick leading rule, thin trailing rule, the two meridians always faintly present.
 * Action : phases alternate convergent → divergent on a φ-scaled clock; the pointer biases which axis
 *          leads, so the frame answers the side you are on.
 *
 * Prototype lane (.js, zero-dep, UMD). Honors prefers-reduced-motion (meridians + a still border).
 *   var f = new DVHalfSweep.Field('#cv', { axis: 'both' }).start();
 */
(function (global) {
  'use strict';
  var PHI = (1 + Math.sqrt(5)) / 2, INV = 1 / PHI;

  function cssVar(n, fb) {
    try { var v = getComputedStyle(document.documentElement).getPropertyValue(n).trim(); return v || fb; }
    catch (e) { return fb; }
  }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function ease(k) { return k < 0 ? 0 : k > 1 ? 1 : k * k * (3 - 2 * k); }

  /* The face arrives as a MouseEvent (DVDirector projects it that way), and this module bound only
   * pointer events — so voice and face reached it not at all. echoOf() mirrors an existing pointer
   * handler onto its mouse counterpart, de-duplicated against real pointer events so a physical mouse
   * cannot fire it twice. Falls back to a no-op when the ladder is not loaded. */
  function echoOf(fn) {
    var PI = global.DVParticipantInput;
    return (PI && PI.echo) ? PI.echo(fn) : fn;
  }

  function Field(canvas, opts) {
    opts = opts || {};
    this.canvas = typeof canvas === 'string' ? document.querySelector(canvas) : canvas;
    if (!this.canvas) return;
    this.ctx = this.canvas.getContext('2d');
    this.reduceMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
    this.axis = opts.axis || 'both';              // 'both' | 'vertical' | 'horizontal'
    this.period = opts.period || 4.2;             // seconds per sweep
    this.thick = opts.thick || 3.0;               // leading rule weight, px @1x
    this._raf = 0; this._last = 0; this._t = 0; this._hidden = false;
    this._px = 0; this._py = 0;
    this._phase = 0;                              // 0 convergent, 1 divergent
    this._k = 0;
    this._spont = [];                             // spontaneous rules
    this._spontT = 0;
  }

  Field.prototype._resize = function () {
    var d = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width  = (this.canvas.clientWidth  || innerWidth)  * d;
    this.canvas.height = (this.canvas.clientHeight || innerHeight) * d;
    this._dpr = d;
  };

  // one rule across the frame: thick leading edge, thin trailing memory
  Field.prototype._rule = function (vertical, pos, alpha, col, lead) {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, d = this._dpr;
    ctx.strokeStyle = 'rgba(' + col + ',' + alpha.toFixed(3) + ')';
    ctx.lineWidth = Math.max(1, (lead ? this.thick : 1) * d);
    ctx.beginPath();
    if (vertical) { ctx.moveTo(pos, 0); ctx.lineTo(pos, H); }
    else          { ctx.moveTo(0, pos); ctx.lineTo(W, pos); }
    ctx.stroke();
  };

  Field.prototype._paint = function () {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, d = this._dpr;
    ctx.clearRect(0, 0, W, H);
    var cy = cssVar('--dv-cyan-rgb', '34,211,238');
    var vi = cssVar('--dv-ink-rgb', '157,78,221');
    var cxm = W / 2, cym = H / 2;                 // the two meridians
    var k = ease(this._k), diverging = this._phase === 1;

    // the meridians themselves — always faintly there, so the division is a
    // standing fact of the frame and not something a sweep invents
    this._rule(true,  cxm, 0.10, cy, false);
    this._rule(false, cym, 0.10, vi, false);

    // the pointer biases which axis leads: the frame answers the side you are on
    var vLead = 0.5 + this._px * 0.28, hLead = 0.5 + this._py * 0.28;

    // VERTICAL cut → two bands travelling horizontally, one per half
    if (this.axis === 'both' || this.axis === 'vertical') {
      var kv = clamp(k * (0.75 + vLead * 0.5), 0, 1);
      var offV = diverging ? kv : (1 - kv);       // 0 at the meridian, 1 at the extremes
      var lx = cxm - offV * cxm, rx = cxm + offV * cxm;
      var aV = (diverging ? 1 - k * 0.65 : 0.35 + k * 0.6);
      this._rule(true, lx, aV * 0.85, cy, true);          // leading, thick
      this._rule(true, rx, aV * 0.85, cy, true);
      var tOff = clamp(offV + (diverging ? -0.10 : 0.10), 0, 1);
      this._rule(true, cxm - tOff * cxm, aV * 0.22, cy, false);   // trailing, thin
      this._rule(true, cxm + tOff * cxm, aV * 0.22, cy, false);
    }

    // HORIZONTAL cut → two bands travelling vertically
    if (this.axis === 'both' || this.axis === 'horizontal') {
      var kh = clamp(k * (0.75 + hLead * 0.5), 0, 1);
      var offH = diverging ? kh : (1 - kh);
      var ty = cym - offH * cym, by = cym + offH * cym;
      var aH = (diverging ? 1 - k * 0.65 : 0.35 + k * 0.6);
      this._rule(false, ty, aH * 0.85, vi, true);
      this._rule(false, by, aH * 0.85, vi, true);
      var tOffH = clamp(offH + (diverging ? -0.10 : 0.10), 0, 1);
      this._rule(false, cym - tOffH * cym, aH * 0.22, vi, false);
      this._rule(false, cym + tOffH * cym, aH * 0.22, vi, false);
    }

    // the meeting: when convergent bands arrive together on the meridian, the
    // frame briefly states the whole division at full weight
    if (!diverging && k > 0.90) {
      var m = (k - 0.90) / 0.10;
      this._rule(true,  cxm, 0.10 + m * 0.55, cy, true);
      this._rule(false, cym, 0.10 + m * 0.55, vi, true);
    }

    // spontaneous rules — unbidden, and placed on φ rather than at random
    for (var i = 0; i < this._spont.length; i++) {
      var sp = this._spont[i];
      var a = Math.sin(clamp(sp.life, 0, 1) * Math.PI) * 0.5;   // rise and go
      this._rule(sp.v, sp.v ? sp.p * W : sp.p * H, a, sp.v ? cy : vi, sp.life > 0.45 && sp.life < 0.75);
    }
  };

  Field.prototype._draw = function (now) {
    var s = this;
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    if (this._hidden) return;
    if (this._last && now - this._last < 1000 / 30) return;
    var dt = this._last ? Math.min(0.05, (now - this._last) / 1000) : 0.016;
    this._last = now; this._t += dt;

    // convergent and divergent trade places; the divergent leg runs 1/φ as long,
    // so the frame spends longer being read inward than being left
    var dur = this.period * (this._phase === 1 ? INV : 1);
    this._k += dt / dur;
    if (this._k >= 1) { this._k = 0; this._phase = this._phase ? 0 : 1; }

    // spontaneous rules at golden positions, never on a grid
    this._spontT += dt;
    if (this._spontT > 1.7) {
      this._spontT = 0;
      if (this._spont.length < 3) {
        var n2 = this._spont.length + (this._t | 0);
        this._spont.push({ v: (n2 % 2) === 0, p: ((n2 * INV) % 1), life: 0 });
      }
    }
    for (var i = this._spont.length - 1; i >= 0; i--) {
      this._spont[i].life += dt / 2.6;
      if (this._spont[i].life >= 1) this._spont.splice(i, 1);
    }
    this._paint();
  };

  Field.prototype._onPointer = function (e) {
    var t = e.touches ? e.touches[0] : e;
    this._px = (t.clientX / innerWidth) * 2 - 1;
    this._py = (t.clientY / innerHeight) * 2 - 1;
    if (this.reduceMotion) this._paint();
  };

  Field.prototype.start = function () {
    var s = this;
    if (!this.canvas) return this;
    this._resize();
    this._onResize = function () { s._resize(); s._paint(); };
    addEventListener('resize', this._onResize);
    this._onVis = function () { s._hidden = document.hidden; };
    document.addEventListener('visibilitychange', this._onVis);
    this._onPt = function (e) { s._onPointer(e); };
    addEventListener('pointermove', this._onPt, { passive: true });
    addEventListener('mousemove', echoOf(this._onPt), { passive: true });
    this._onPace = function (e) { var v = e.detail && e.detail.value; if (v) s.period = 4.2 / v; };
    document.addEventListener('dv:pace', this._onPace);
    if (this.reduceMotion) { this._k = 1; this._phase = 0; this._paint(); return this; }
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    return this;
  };
  Field.prototype.stop = function () {
    cancelAnimationFrame(this._raf); this._raf = 0;
    removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVis);
    removeEventListener('pointermove', this._onPt);
    removeEventListener('mousemove', echoOf(this._onPt));
    document.removeEventListener('dv:pace', this._onPace);
    return this;
  };

  var DV = { Field: Field, version: '1.0.0' };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVHalfSweep = DV;
})(typeof window !== 'undefined' ? window : this);
