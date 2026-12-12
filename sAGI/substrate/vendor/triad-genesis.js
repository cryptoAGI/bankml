/*!
 * DeltaVerse nGn — triad genesis (three points, and everything after).
 *
 * The whole substrate is argued from one move: a point, a second point, a third, and the triangle they
 * imply. Nothing is drawn that is not built out of that triad.
 *
 *   I    THE POINT        one vertex out of the void
 *   II   THE SECOND       a second point — and with it the first LINE, which is direction but not yet extent
 *   III  THE THIRD        the third point closes the figure: the first bounded thing
 *   IV   TRIANGULATION    the triad subdivides at its own centroid — one triangle becomes three
 *   V    THE DUPLICATE    the triangle copies itself and the copy turns; two triangles overlaid at a
 *                         half-turn are a SQUARE'S diagonals — the second figure was already inside the first
 *   VI   THE THIRD FIGURE a third copy lifts off the plane. Three triangles at a third-turn each is the
 *                         tetrahedron seen flat: depth, expressed by nothing but rotation
 *   VII  THE SPIN         a triangle turned fast enough IS a circle — the limit of the polygon, shown by
 *                         letting the eye integrate what the geometry never claims
 *   VIII THE JOIN         the standalone figures find each other: shared edges fuse, and the compound is
 *                         more than either — still nothing but the three points, repeated and related
 *
 * Every stage stands alone and is legible on its own; the sequence is the argument that they are the
 * same object at different counts. π and φ set the rates: the spin approaches the circle on a π period,
 * the copies are offset by the golden angle so no two ever align.
 *
 * Prototype lane (.js, zero-dep, UMD). Honors prefers-reduced-motion (holds the finished compound).
 *   var f = new DVTriadGenesis.Field('#cv', { loop: true }).start();
 *   f.stage(4);            // jump to a stage
 *   f.on('stage', fn);     // { n, name }
 */
(function (global) {
  'use strict';
  var TAU = Math.PI * 2, PHI = (1 + Math.sqrt(5)) / 2, GOLD = Math.PI * (3 - Math.sqrt(5));
  var STAGES = ['point','second','third','triangulation','duplicate','depth','spin','join'];

  function cssVar(n, fb) {
    try { var v = getComputedStyle(document.documentElement).getPropertyValue(n).trim(); return v || fb; }
    catch (e) { return fb; }
  }
  function lerp(a, b, k) { return a + (b - a) * k; }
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
    this.hold = opts.hold || 3.4;          // seconds per stage
    this.loop = opts.loop !== false;
    this.R = opts.radius || 0.22;          // triangle radius, fraction of the short side
    this._raf = 0; this._last = 0; this._t = 0; this._hidden = false;
    this._stage = 0; this._k = 0; this._subs = {};
    this._px = 0; this._py = 0;
  }

  Field.prototype.on = function (ev, fn) { (this._subs[ev] = this._subs[ev] || []).push(fn); return this; };
  Field.prototype._emit = function (ev, d) { var a = this._subs[ev]; if (a) for (var i=0;i<a.length;i++) try { a[i](d); } catch (e) {} };

  Field.prototype._resize = function () {
    var d = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width  = (this.canvas.clientWidth  || innerWidth)  * d;
    this.canvas.height = (this.canvas.clientHeight || innerHeight) * d;
    this._dpr = d;
  };

  // the three points of a triangle, at radius r, turned by a
  function triad(cx, cy, r, a) {
    var p = [];
    for (var i = 0; i < 3; i++) { var t = a + i * TAU / 3; p.push([cx + Math.cos(t) * r, cy + Math.sin(t) * r]); }
    return p;
  }
  // one triangle becomes three, about its own centroid
  function subdivide(P) {
    var c = [(P[0][0]+P[1][0]+P[2][0])/3, (P[0][1]+P[1][1]+P[2][1])/3];
    return [[P[0],P[1],c],[P[1],P[2],c],[P[2],P[0],c]];
  }

  Field.prototype._paint = function () {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, d = this._dpr;
    ctx.clearRect(0, 0, W, H);
    var cx = W/2 + this._px * W * 0.04, cy = H/2 + this._py * H * 0.04;
    var R = Math.min(W, H) * this.R;
    var cyan = cssVar('--dv-cyan-rgb', '34,211,238'), ink = cssVar('--dv-ink-rgb', '157,78,221');
    var s = this._stage, k = ease(this._k), t = this._t;

    function dot(x, y, r, a, col) {
      ctx.fillStyle = 'rgba(' + col + ',' + a + ')';
      ctx.beginPath(); ctx.arc(x, y, r, 0, TAU); ctx.fill();
    }
    function tri(P, a, col, w) {
      ctx.strokeStyle = 'rgba(' + col + ',' + a + ')';
      ctx.lineWidth = (w || 1.1) * d;
      ctx.beginPath(); ctx.moveTo(P[0][0],P[0][1]); ctx.lineTo(P[1][0],P[1][1]); ctx.lineTo(P[2][0],P[2][1]); ctx.closePath(); ctx.stroke();
    }

    var base = triad(cx, cy, R, -Math.PI/2 + t * 0.06);
    var vr = 2.6 * d;

    // I — the point
    if (s === 0) { dot(base[0][0], base[0][1], vr * (0.5 + k), 0.35 + 0.6*k, cyan); }

    // II — the second point, and the line between: direction, not yet extent
    else if (s === 1) {
      dot(base[0][0], base[0][1], vr, 0.9, cyan);
      var p1 = [lerp(base[0][0], base[1][0], k), lerp(base[0][1], base[1][1], k)];
      ctx.strokeStyle = 'rgba(' + cyan + ',' + (0.5*k) + ')'; ctx.lineWidth = 1.1*d;
      ctx.beginPath(); ctx.moveTo(base[0][0],base[0][1]); ctx.lineTo(p1[0],p1[1]); ctx.stroke();
      dot(p1[0], p1[1], vr, 0.9, cyan);
    }

    // III — the third point closes it: the first bounded thing
    else if (s === 2) {
      var p2 = [lerp(base[1][0], base[2][0], k), lerp(base[1][1], base[2][1], k)];
      tri([base[0], base[1], p2], 0.28 + 0.5*k, cyan);
      for (var i2 = 0; i2 < 3; i2++) dot(base[i2][0], base[i2][1], vr, i2 === 2 ? k : 0.9, cyan);
    }

    // IV — triangulation: one becomes three, about its own centroid
    else if (s === 3) {
      tri(base, 0.5, cyan);
      var parts = subdivide(base);
      for (var i3 = 0; i3 < 3; i3++) tri(parts[i3], 0.20 + 0.5 * k, ink, 0.9);
      for (var j3 = 0; j3 < 3; j3++) dot(base[j3][0], base[j3][1], vr, 0.9, cyan);
    }

    // V — the duplicate: two triangles at a half-turn share a square's diagonals
    else if (s === 4) {
      tri(base, 0.55, cyan);
      var b2 = triad(cx, cy, R, -Math.PI/2 + Math.PI * k + t * 0.06);
      tri(b2, 0.20 + 0.45*k, ink);
      if (k > 0.75) {                              // the square the pair implies
        var q = 0.5 * (k - 0.75) / 0.25;
        ctx.strokeStyle = 'rgba(' + cyan + ',' + (0.28*q) + ')'; ctx.lineWidth = 0.9*d;
        ctx.strokeRect(cx - R*0.72, cy - R*0.72, R*1.44, R*1.44);
      }
    }

    // VI — the third figure lifts: three triangles a third-turn apart read as a tetrahedron
    else if (s === 5) {
      for (var c6 = 0; c6 < 3; c6++) {
        var a6 = -Math.PI/2 + c6 * (TAU/3) * k + t * 0.06;
        var sc = 1 - c6 * 0.14 * k;               // the lift: each copy a little further off
        tri(triad(cx, cy - c6 * R * 0.16 * k, R * sc, a6), 0.5 - c6*0.12, c6 === 1 ? ink : cyan);
      }
    }

    // VII — the spin: a triangle turned fast enough IS a circle
    else if (s === 6) {
      var spin = t * (2 + 26 * k);                 // rate climbs toward the limit
      var n = Math.max(1, Math.round(1 + 22 * k)); // and the eye is given the integration
      for (var i7 = 0; i7 < n; i7++) {
        var a7 = -Math.PI/2 + spin + i7 * GOLD;    // golden angle: no two copies align
        tri(triad(cx, cy, R, a7), 0.34 / Math.sqrt(n) + 0.06, i7 % 2 ? ink : cyan, 0.8);
      }
      if (k > 0.6) {                                // the circle it becomes
        ctx.strokeStyle = 'rgba(' + cyan + ',' + (0.42 * (k-0.6)/0.4) + ')'; ctx.lineWidth = 1.2*d;
        ctx.beginPath(); ctx.arc(cx, cy, R, 0, TAU); ctx.stroke();
      }
    }

    // VIII — the join: the standalone figures find each other and fuse
    else {
      var ring = 3 + Math.round(3 * k);
      for (var i8 = 0; i8 < ring; i8++) {
        var a8 = i8 * TAU / ring + t * 0.10;
        var jx = cx + Math.cos(a8) * R * 0.92 * k, jy = cy + Math.sin(a8) * R * 0.92 * k;
        tri(triad(jx, jy, R * (0.62 - 0.12*k), -Math.PI/2 + a8), 0.42, i8 % 2 ? ink : cyan, 0.9);
      }
      tri(base, 0.30 + 0.3*k, cyan, 1.3);
      // shared edges: the compound is more than either figure
      ctx.strokeStyle = 'rgba(' + ink + ',' + (0.22 * k) + ')'; ctx.lineWidth = 0.8*d;
      ctx.beginPath(); ctx.arc(cx, cy, R * 0.92 * k, 0, TAU); ctx.stroke();
    }
  };

  Field.prototype.stage = function (n) {
    this._stage = ((n % STAGES.length) + STAGES.length) % STAGES.length;
    this._k = 0; this._emit('stage', { n: this._stage, name: STAGES[this._stage] });
    return this;
  };

  Field.prototype._draw = function (now) {
    var s = this;
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    if (this._hidden) return;
    if (this._last && now - this._last < 1000/30) return;
    var dt = this._last ? Math.min(0.05, (now - this._last)/1000) : 0.016;
    this._last = now; this._t += dt;
    this._k += dt / this.hold;
    if (this._k >= 1) {
      if (this._stage < STAGES.length - 1) this.stage(this._stage + 1);
      else if (this.loop) this.stage(0);
      else this._k = 1;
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
    if (this.reduceMotion) { this._stage = STAGES.length - 1; this._k = 1; this._paint(); return this; }
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    return this;
  };
  Field.prototype.stop = function () {
    cancelAnimationFrame(this._raf); this._raf = 0;
    removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVis);
    removeEventListener('pointermove', this._onPt);
    removeEventListener('mousemove', echoOf(this._onPt));
    return this;
  };

  var DV = { Field: Field, STAGES: STAGES, version: '1.0.0' };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVTriadGenesis = DV;
})(typeof window !== 'undefined' ? window : this);
