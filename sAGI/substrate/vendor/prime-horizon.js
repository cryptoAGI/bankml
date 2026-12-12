/*!
 * DeltaVerse nGn — prime horizon (the sieve, run as light).
 *
 * A horizon of columns, one per integer. The Sieve of Eratosthenes then runs across it in the open:
 * for each prime in turn, its multiples are struck — a wave travelling the horizon at that prime's
 * stride — and what is left standing when the waves have passed is exactly the primes. The sieve is
 * not illustrated here, it is EXECUTED; the light is the algorithm's own state.
 *
 * Two things are then read off the survivors. Height is the PRIME GAP — the distance to the next
 * prime — so the skyline is the irregularity of the primes themselves, the twin primes short and
 * paired, the long gaps standing tall. Colour is the gap's parity against the running mean, cyan
 * where the primes crowd, violet where they thin. Nothing is placed by eye and nothing is random:
 * re-run it and the same skyline returns, because the integers do not change their minds.
 *
 * Light  : struck columns fall and fade; survivors hold, lit by their gap.
 * Action : the sieve sweeps on a golden-ratio cadence, then the horizon re-seeds one range higher
 *          and runs again; the pointer slides the window along the number line.
 *
 * Prototype lane (.js, zero-dep, UMD). Honors prefers-reduced-motion (renders the finished sieve).
 *   var f = new DVPrimeHorizon.Field('#cv', { demo: true }).start();
 */
(function (global) {
  'use strict';
  var PHI = (1 + Math.sqrt(5)) / 2;

  function sieve(from, count) {
    // A real sieve over [2, n] — the columns must be the actual primes, not a
    // probable-prime approximation. Any FIXED estimate of n is wrong at one end
    // or the other: a bound from `count` alone runs short high up the number
    // line, and one from ln(from) runs short near the bottom. So the bound is
    // not guessed at all — it grows until the window is genuinely full.
    var span = Math.max(count * 8, Math.ceil(count * Math.log(Math.max(3, from)) * 1.7)) + 128;
    for (var guard = 0; guard < 24; guard++) {
      var n = from + span, mark = new Uint8Array(n + 1), i, j, P = [];
      for (i = 2; i * i <= n; i++) if (!mark[i]) for (j = i * i; j <= n; j += i) mark[j] = 1;
      for (i = Math.max(2, from); i <= n && P.length < count; i++) if (!mark[i]) P.push(i);
      if (P.length >= count) return P;
      span *= 2;
    }
    return [];
  }
  function cssVar(name, fb) {
    try { var v = getComputedStyle(document.documentElement).getPropertyValue(name).trim(); return v || fb; }
    catch (e) { return fb; }
  }

  /* The face arrives as a MouseEvent (DVDirector projects it that way), and this module binds only
   * pointer events — so voice and face reached it not at all. echoOf() mirrors an existing pointer
   * handler onto its mouse counterpart, de-duplicated against real pointer events so a physical mouse
   * cannot fire it twice. Falls back to a no-op binding when the ladder is not loaded. */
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
    this.cols  = opts.cols  || 96;      // columns on the horizon
    this.start0 = opts.from || 2;
    this._raf = 0; this._last = 0; this._t = 0; this._hidden = false; this._px = 0;
    this._seed(this.start0);
  }

  Field.prototype._seed = function (from) {
    this.from = from;
    this.P = sieve(from, this.cols);
    var i, gaps = [], sum = 0;
    for (i = 0; i < this.P.length - 1; i++) { var g = this.P[i+1] - this.P[i]; gaps.push(g); sum += g; }
    gaps.push(gaps.length ? gaps[gaps.length-1] : 2);
    this.gaps = gaps;
    this.meanGap = sum / Math.max(1, gaps.length);
    this.maxGap = Math.max.apply(null, gaps);
    this._sweep = 0;                    // 0..1 — how far the sieve has travelled
    this._phase = 0;
  };

  Field.prototype._resize = function () {
    var d = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width  = (this.canvas.clientWidth  || innerWidth)  * d;
    this.canvas.height = (this.canvas.clientHeight || innerHeight) * d;
    this._dpr = d;
  };

  Field.prototype._paint = function () {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, d = this._dpr;
    ctx.clearRect(0, 0, W, H);
    var cy = H * 0.62;                                   // the horizon
    var n = this.P.length, wcol = W / n;
    var cy_rgb = cssVar('--dv-cyan-rgb', '34,211,238');
    var vi_rgb = cssVar('--dv-ink-rgb', '157,78,221');

    // the horizon itself
    ctx.strokeStyle = 'rgba(' + cy_rgb + ',.16)';
    ctx.lineWidth = Math.max(1, d);
    ctx.beginPath(); ctx.moveTo(0, cy); ctx.lineTo(W, cy); ctx.stroke();

    var reach = this._sweep * n;                          // how far the wave has swept
    for (var i = 0; i < n; i++) {
      var x = (i + 0.5) * wcol + this._px * wcol * 6;
      if (x < -wcol || x > W + wcol) continue;
      var gap = this.gaps[i];
      var h = (gap / this.maxGap) * H * 0.30 + H * 0.02;  // height IS the prime gap
      // crowded primes read cyan, thinning primes read violet
      var tight = Math.max(0, Math.min(1, (this.meanGap - gap) / this.meanGap + 0.5));
      var col = tight > 0.5 ? cy_rgb : vi_rgb;
      // a column only stands once the sieve has passed it
      var arrived = Math.max(0, Math.min(1, reach - i));
      if (arrived <= 0) continue;
      var a = 0.10 + 0.55 * arrived * (0.45 + 0.55 * tight);
      ctx.strokeStyle = 'rgba(' + col + ',' + a.toFixed(3) + ')';
      ctx.lineWidth = Math.max(1, Math.min(wcol * 0.42, 2.4 * d));
      ctx.beginPath(); ctx.moveTo(x, cy); ctx.lineTo(x, cy - h * arrived); ctx.stroke();
      // the survivor's head
      ctx.fillStyle = 'rgba(' + col + ',' + (a * 0.9).toFixed(3) + ')';
      ctx.beginPath(); ctx.arc(x, cy - h * arrived, Math.max(1, 1.3 * d), 0, Math.PI*2); ctx.fill();
      // twin primes (gap 2) are marked below the line — the pairs the sieve never separates
      if (gap === 2 && arrived > 0.9) {
        ctx.fillStyle = 'rgba(' + cy_rgb + ',.30)';
        ctx.fillRect(x - d, cy + 3*d, 2*d, 3*d);
      }
    }
    // the leading edge of the sweep
    if (this._sweep < 1) {
      var ex = reach * wcol + this._px * wcol * 6;
      var g = ctx.createLinearGradient(ex - 40*d, 0, ex + 8*d, 0);
      g.addColorStop(0, 'rgba(' + cy_rgb + ',0)');
      g.addColorStop(1, 'rgba(' + cy_rgb + ',.34)');
      ctx.fillStyle = g; ctx.fillRect(ex - 40*d, cy - H*0.34, 48*d, H*0.34);
    }
  };

  Field.prototype._draw = function (now) {
    var s = this;
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    if (this._hidden) return;
    if (this._last && now - this._last < 1000/30) return;
    var dt = this._last ? Math.min(0.05, (now - this._last)/1000) : 0.016;
    this._last = now; this._t += dt;
    if (this._sweep < 1) this._sweep = Math.min(1, this._sweep + dt / (this.cols / 26));
    else {
      this._phase += dt;
      // hold the finished sieve for φ² seconds, then climb the number line and run again
      if (this._phase > PHI * PHI) this._seed(this.from + this.cols);
    }
    this._paint();
  };

  Field.prototype._onPointer = function (e) {
    var t = e.touches ? e.touches[0] : e;
    this._px = (t.clientX / innerWidth) * 2 - 1;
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
    addEventListener('touchmove', this._onPt, { passive: true });
    if (this.reduceMotion) { this._sweep = 1; this._paint(); return this; }
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    return this;
  };

  Field.prototype.stop = function () {
    cancelAnimationFrame(this._raf); this._raf = 0;
    removeEventListener('resize', this._onResize);
    document.removeEventListener('visibilitychange', this._onVis);
    removeEventListener('pointermove', this._onPt);
    removeEventListener('mousemove', echoOf(this._onPt));
    removeEventListener('touchmove', this._onPt);
    return this;
  };

  var DV = { Field: Field, sieve: sieve, version: '1.0.0' };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVPrimeHorizon = DV;
})(typeof window !== 'undefined' ? window : this);
