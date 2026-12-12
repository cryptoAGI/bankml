/*!
 * DeltaVerse nGn — platonic lattice (the five solids, and the ratio that builds three of them).
 *
 * The five Platonic solids turn in a lattice, wireframe only, one dissolving into the next. Nothing
 * here is drawn by hand: every vertex is GENERATED from its definition, and three of the five are
 * generated from φ — the icosahedron's twelve vertices are the corners of three mutually perpendicular
 * golden rectangles (0, ±1, ±φ and cyclic permutations), and the dodecahedron is its dual, built from
 * the cube's eight corners plus the same golden rectangles at (0, ±1/φ, ±φ). The cube and octahedron
 * are each other's duals; the tetrahedron is its own. So the lattice is not five shapes, it is two
 * dual pairs and a self-dual, and the ratio that generates the last pair is the one the DeltaVerse
 * proportions everything else by.
 *
 * Light  : cyan edges over the void, vertices as ink points; the active solid at full strength while
 *          the next bleeds in behind it, so the form is always mid-becoming rather than static.
 * Action : time turns the lattice on two axes at rates in a golden ratio (never repeating); the
 *          pointer leans it; each solid holds for a beat proportional to its face count.
 *
 * Prototype lane (.js, zero-dep, UMD). Honors prefers-reduced-motion (one static frame, still leans).
 *   var f = new DVPlatonicLattice.Field('#cv', { demo: true }).start();
 */
(function (global) {
  'use strict';
  var PHI = (1 + Math.sqrt(5)) / 2, INV = 1 / PHI;

  // ── the five, generated ────────────────────────────────────────────────
  function edgesByLength(V, tol) {
    // Two vertices of a regular solid share an edge exactly when they sit at the
    // MINIMUM separation in the set — so the edge list falls out of the geometry
    // instead of being typed in and mistyped.
    var best = Infinity, i, j, d, E = [];
    for (i = 0; i < V.length; i++) for (j = i + 1; j < V.length; j++) {
      d = dist(V[i], V[j]); if (d < best - 1e-9) best = d;
    }
    for (i = 0; i < V.length; i++) for (j = i + 1; j < V.length; j++) {
      if (Math.abs(dist(V[i], V[j]) - best) < (tol || 1e-6)) E.push([i, j]);
    }
    return E;
  }
  function dist(a, b) { var x = a[0]-b[0], y = a[1]-b[1], z = a[2]-b[2]; return Math.sqrt(x*x+y*y+z*z); }
  function norm(V) {
    var m = 0, i; for (i = 0; i < V.length; i++) m = Math.max(m, Math.hypot(V[i][0], V[i][1], V[i][2]));
    return V.map(function (p) { return [p[0]/m, p[1]/m, p[2]/m]; });
  }
  function perms3(a, b, c) {   // the three cyclic permutations
    return [[a,b,c],[c,a,b],[b,c,a]];
  }
  function build() {
    var V, out = [], s;

    // tetrahedron — alternate corners of the cube (self-dual, 4 faces)
    V = [[1,1,1],[1,-1,-1],[-1,1,-1],[-1,-1,1]];
    out.push({ id:'tetrahedron', faces:4, V:norm(V) });

    // octahedron — the cube's dual, 8 faces
    V = [[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]];
    out.push({ id:'octahedron', faces:8, V:norm(V) });

    // cube — 6 faces
    V = []; for (var a=-1;a<=1;a+=2) for (var b=-1;b<=1;b+=2) for (var c=-1;c<=1;c+=2) V.push([a,b,c]);
    out.push({ id:'cube', faces:6, V:norm(V) });

    // icosahedron — three golden rectangles, 20 faces
    V = [];
    for (s = 0; s < 3; s++) for (var u=-1;u<=1;u+=2) for (var v=-1;v<=1;v+=2)
      V.push(perms3(0, u, v*PHI)[s]);
    out.push({ id:'icosahedron', faces:20, V:norm(V) });

    // dodecahedron — the icosahedron's dual: the cube plus (0, ±1/φ, ±φ), 12 faces
    V = [];
    for (var a2=-1;a2<=1;a2+=2) for (var b2=-1;b2<=1;b2+=2) for (var c2=-1;c2<=1;c2+=2) V.push([a2,b2,c2]);
    for (s = 0; s < 3; s++) for (var u2=-1;u2<=1;u2+=2) for (var v2=-1;v2<=1;v2+=2)
      V.push(perms3(0, u2*INV, v2*PHI)[s]);
    out.push({ id:'dodecahedron', faces:12, V:norm(V) });

    out.forEach(function (o) { o.E = edgesByLength(o.V); });
    return out;
  }
  var SOLIDS = build();
  // index of each solid's dual: tetra↔tetra (self), octa↔cube, cube↔octa,
  // icosa↔dodeca, dodeca↔icosa — the pairing the lattice makes visible
  var DUAL = [0, 2, 1, 4, 3];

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
    this.scale  = opts.scale || 0.34;
    this.scope  = opts.scope == null ? 0.5 : opts.scope;   // 0..1 — how deep the lattice is seen
    this.maxPop = opts.pop   || 9;                          // hard ceiling on live solids
    this.nested = opts.nested !== false;                    // duals inside their partners
    this._raf = 0; this._last = 0; this._t = 0; this._hidden = false;
    this._px = 0; this._py = 0; this._pool = []; this._spawnT = 0;
    this._seed();
  }

  // ── the population ─────────────────────────────────────────────────────
  // Solids are not a slideshow any more: several exist at once at different
  // DEPTHS, each spawned far away, travelling toward the viewer, and retiring as
  // it passes. z is the whole model — it sets scale, alpha, line weight and draw
  // order, so the lattice reads as a volume you are inside rather than a figure
  // you are shown.
  Field.prototype._spawn = function (z) {
    var si = (Math.random() * SOLIDS.length) | 0;
    return {
      s: si,
      z: z == null ? 1 : z,                    // 1 = far, 0 = at the viewer
      spin: Math.random() * 6.283,
      rate: 0.10 + Math.random() * 0.22,       // its own turn rate
      tilt: (Math.random() - 0.5) * 0.9,
      ox: (Math.random() - 0.5) * 0.7,         // off-axis, so they do not stack
      oy: (Math.random() - 0.5) * 0.5,
      born: 0,
      // the dual rides inside at 1/φ — the pairing made visible
      dual: this.nested && Math.random() < 0.45 ? DUAL[si] : -1
    };
  };
  Field.prototype._seed = function () {
    this._pool.length = 0;
    var n = this._popTarget();
    for (var i = 0; i < n; i++) this._pool.push(this._spawn(i / n));
  };
  Field.prototype._popTarget = function () {
    return Math.max(2, Math.round(2 + this.scope * (this.maxPop - 2)));
  };

  Field.prototype._resize = function () {
    var d = Math.min(devicePixelRatio || 1, 2);
    this.canvas.width  = (this.canvas.clientWidth  || innerWidth)  * d;
    this.canvas.height = (this.canvas.clientHeight || innerHeight) * d;
    this._dpr = d;
  };

  Field.prototype._project = function (p, ry, rx, cx, cy, r, zoff) {
    var x = p[0], y = p[1], z = p[2], c, s, t;
    c = Math.cos(ry); s = Math.sin(ry); t = x*c - z*s; z = x*s + z*c; x = t;
    c = Math.cos(rx); s = Math.sin(rx); t = y*c - z*s; z = y*s + z*c; y = t;
    var k = 2.6 / (2.6 + z + zoff);
    return [cx + x*r*k, cy + y*r*k, z, k];
  };

  Field.prototype._drawOne = function (inst, alpha, cx, cy, R, edge, ink) {
    var ctx = this.ctx, d = this._dpr;
    var solid = SOLIDS[inst.s];
    // depth drives everything: nearer is larger, brighter and heavier
    var near = 1 - inst.z;
    var zoff = inst.z * 5.2;                       // pushes far solids down the perspective
    var r = R * (0.42 + near * 0.85);
    var px = cx + inst.ox * R * (0.5 + near), py = cy + inst.oy * R * (0.5 + near);
    var ry = this._t * inst.rate + inst.spin + this._px * 0.55;
    var rx = this._t * inst.rate * INV + inst.tilt + this._py * 0.42;
    var a = alpha * (0.10 + near * 0.85);

    function draw(sol, rr, colA, colB) {
      var P = [], i;
      for (i = 0; i < sol.V.length; i++) P.push(this._project(sol.V[i], ry, rx, px, py, rr, zoff));
      ctx.lineWidth = Math.max(0.5, (0.5 + near * 1.3) * d);
      for (i = 0; i < sol.E.length; i++) {
        var A = P[sol.E[i][0]], B = P[sol.E[i][1]];
        var dep = (A[3] + B[3]) / 2;
        ctx.strokeStyle = 'rgba(' + colA + ',' + (a * (0.14 + 0.56 * (dep - 0.55))).toFixed(3) + ')';
        ctx.beginPath(); ctx.moveTo(A[0], A[1]); ctx.lineTo(B[0], B[1]); ctx.stroke();
      }
      for (i = 0; i < P.length; i++) {
        var v = P[i];
        ctx.fillStyle = 'rgba(' + colB + ',' + (a * 0.5 * v[3]).toFixed(3) + ')';
        ctx.beginPath(); ctx.arc(v[0], v[1], Math.max(0.6, 1.4 * d * v[3]), 0, Math.PI*2); ctx.fill();
      }
    }
    draw.call(this, solid, r, edge, ink);
    // the dual, nested at 1/φ and counter-turning — the pair shown as one object
    if (inst.dual >= 0) {
      var sav = this._t; this._t = -sav * 0.7;
      draw.call(this, SOLIDS[inst.dual], r * INV, ink, edge);
      this._t = sav;
    }
  };

  Field.prototype._paint = function () {
    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height;
    ctx.clearRect(0, 0, W, H);
    var cx = W/2, cy = H/2, R = Math.min(W, H) * this.scale;
    var edge = cssVar('--dv-cyan-rgb', '34,211,238');
    var ink  = cssVar('--dv-ink-rgb',  '157,78,221');
    // far to near, so nearer solids occlude correctly
    var order = this._pool.slice().sort(function (a, b) { return b.z - a.z; });
    for (var i = 0; i < order.length; i++) {
      var inst = order[i];
      // fade in from the far plane, fade out as it passes the viewer
      var fadeIn = Math.min(1, inst.born / 1.6);
      var fadeOut = inst.z < 0.10 ? Math.max(0, inst.z / 0.10) : 1;
      this._drawOne(inst, fadeIn * fadeOut, cx, cy, R, edge, ink);
    }
  };

  Field.prototype._draw = function (now) {
    var s = this;
    this._raf = requestAnimationFrame(function (n) { s._draw(n); });
    if (this._hidden) return;
    if (this._last && now - this._last < 1000/30) return;
    var dt = this._last ? Math.min(0.05, (now - this._last)/1000) : 0.016;
    this._last = now; this._t += dt;

    // travel toward the viewer; retire past it; keep the population at scope
    var want = this._popTarget();
    for (var i = this._pool.length - 1; i >= 0; i--) {
      var p = this._pool[i];
      p.born += dt;
      p.z -= dt * (0.020 + 0.030 * (1 - this.scope));   // a tighter scope moves faster
      if (p.z <= 0) this._pool.splice(i, 1);
    }
    this._spawnT += dt;
    if (this._pool.length < want && this._spawnT > 0.6) { this._spawnT = 0; this._pool.push(this._spawn(1)); }
    while (this._pool.length > want) this._pool.pop();

    this._paint();
  };

  // ── z interaction: the wheel sets SCOPE ────────────────────────────────
  // Not a zoom — scope. Widening it deepens the volume, admits more solids and
  // slows their approach, so the lattice becomes something you look INTO.
  Field.prototype.setScope = function (v) {
    this.scope = clamp01(v);
    var want = this._popTarget();
    while (this._pool.length < want) this._pool.push(this._spawn(0.6 + Math.random() * 0.4));
    while (this._pool.length > want) this._pool.pop();
    return this.scope;
  };
  function clamp01(v) { return v < 0 ? 0 : v > 1 ? 1 : v; }

  Field.prototype._onPointer = function (e) {
    var t = e.touches ? e.touches[0] : e;
    this._px = (t.clientX / innerWidth) * 2 - 1;
    this._py = (t.clientY / innerHeight) * 2 - 1;
    if (this.reduceMotion) this._paint();     // still answers the pointer when motion is off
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
    this._onWheel = function (e) { s.setScope(s.scope - e.deltaY * 0.0008); };
    addEventListener('wheel', this._onWheel, { passive: true });
    if (this.reduceMotion) {
      /* A reduced-motion still must be a FINISHED picture, not the first frame of one. This painted
       * immediately, before the depth population had spawned anything, so the still was very nearly
       * empty — motion was off and there was also nothing to look at, which is not what the setting asks
       * for. Advance the field silently to a settled state first, then paint once and hold it. */
      for (var w = 0; w < 240; w++) this._draw(w * 40);
      cancelAnimationFrame(this._raf); this._raf = 0;
      this._paint();
      return this;
    }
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
    if (this._onWheel) removeEventListener('wheel', this._onWheel);
    return this;
  };

  var DV = { Field: Field, solids: SOLIDS, duals: DUAL, phi: PHI, version: '2.0.0' };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVPlatonicLattice = DV;
})(typeof window !== 'undefined' ? window : this);
