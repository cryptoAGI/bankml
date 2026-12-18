/*!
 * SPDX-License-Identifier: MIT
 * bankML's copy of DeltaVerse's engine/ngn/deltaverse-substrate.js (MIT, LICENSE-DeltaVerse), taken 2026-12-18, so
 * the ground can spell bankML's words: the letterforms b, a, n, k (lower case, on an x-height of 0.42), M and N; the
 * word keeps its case wherever a letterform of that case exists; and it is DVWordmark, taking the name DVDeltaverse
 * only where no DeltaVerse ground is loaded. One file in two places, byte for byte: sAGI/substrate/wordmark.js
 * (Savante's ground, SAVANTE) and hf/space/deltaverse-substrate.js (the Space's, bankML).
 *
 * deltaverse-substrate.js — DVDeltaverse · the wordmark as a triangulated 3D layer
 *
 * WHAT IT IS
 *   The word DELTAVERSE is not drawn as text. Each of its ten letters is a point
 *   cloud sampled along authored strokes, Delaunay-triangulated (Bowyer–Watson)
 *   and alpha-filtered so the mesh hugs the letterform. The ten meshes are placed
 *   on a bent ribbon in 3D and perspective-projected, so the wordmark has depth,
 *   parallax and a per-letter facing.
 *
 * LIGHT / ACTION MAPPING — every letter is its own instrument. Four channels of
 * participant action map to substrate reaction, per letter, independently:
 *   onhover   pointer inside a letter's projected hull      → that letter charges, its
 *             triangles light from the hovered vertex outward, emits 'hover'
 *   onview    the letter enters the viewport (IntersectionObserver) and, when the
 *             eyes are on, face proximity/engagement (Senses.face) → a reading sweep
 *             walks D→E→L→T→A→V→E→R→S→E at the pace of attention, emits 'view'
 *   ongesture Senses 'gesture' (jawOpen · smile · browsUp · eyebrowLift · shrug) →
 *             each gesture owns a letter; the letter SUBDIVIDES (Steiner points at
 *             triangle centroids, re-triangulated) — the mesh literally becomes more
 *             geometrically advanced the more the participant expresses. Decays back.
 *   onheard   Senses audio bands[4] spread across the ten letters (D E L | T A V |
 *             E R S | E), level → breath, inflection → shear, 'peak' → a ripple that
 *             crosses the wordmark letter by letter at the speed of sound on the page
 *
 * STARTUP SEQUENCE — extrapolated from classic-startup's CRT self-test and
 * genesis-loop's point→triangle→sphere meditation, carried further into the mark:
 *   void → one point → three points → the triangle → recursive subdivision
 *   (Sierpinski depth 3) → the points scatter and fly to their letter vertices →
 *   each letter triangulates in turn, left to right, with a snap flash → settle →
 *   live. Waits for the participant exactly as the CRT boot waits for input.
 *
 * DEGRADES: no senses → pointer + view + an ambient FrequencySource tide; no
 * pointer → the reading sweep alone; prefers-reduced-motion → the settled mark,
 * no startup animation, still fully interactive.
 *
 * USAGE
 *   var f = new DVDeltaverse.Field('#bg', { demo: true }).start();
 *   opts: demo · scale (read every frame, may be changed live) · depth · word · maxDpr (default 2)
 *   f.attachSenses(DVDirector.Senses); f.attachFrequency(fs);
 *   f.on('letter', function (d) { ... }); f.replay();
 */
(function (global) {
  'use strict';

  var doc = global.document;
  var WORD = 'DELTAVERSE';

  // The mark reads itself. Each letter is ONE ASPECT of the DeltaVerse holding
  // THREE terms — a triad, which is why the mesh is triangulated: three points
  // make the face.
  //
  // THE THREE PATTERN — this, that, and the other thing:
  //   [0] THIS            the aspect stated plainly
  //   [1] THAT            its near neighbour, obviously of a piece with it
  //   [2] THE OTHER THING deliberately oblique — a real part of the verse that
  //                       shares only the letter. The three need not relate; the
  //                       letter is what relates them.
  //
  // E occurs three times and each E is a DIFFERENT aspect with a different triad:
  // the duplicated letter is not duplicated meaning. Same glyph, three readings.
  //
  // WHICH face you see depends on HOW you engaged the letter:
  //   pointer → [0] · expression → [1] · voice → [2] · attention → cycles
  // Override with opts.acronym (10 × 3 strings).
  var ACRONYM = [
    /* D · how it runs    */['Decentralized Execution', 'Deterministic Addressing', 'Dreaming Machines'],
    /* E · how it arises  */['Emergent Expression', 'Economic Gravity', 'Ears and Eyes'],
    /* L · the record     */['Ledger Logic', 'Light and Action', 'Lunar Consolidation'],
    /* T · what holds     */['Triangulated Trust', 'Tokenized Title', 'The Five Hundred Twelve'],
    /* A · who acts       */['Autonomous Agents', 'Attested Authorship', 'Arc and Arweave'],
    /* V · what is worth  */['Verifiable Value', 'Vaulted Keys', 'Voice and Vision'],
    /* E · how it settles */['Encrypted Exchange', 'Effortless Settlement', 'Eight Hour Watches'],
    /* R · what is owed   */['Reputation Rails', 'Recursive Refinement', 'Rainbow Arcs'],
    /* S · the ground     */['Sovereign Substrate', 'Signed State', 'Sierpinski Descent'],
    /* E · what it becomes*/['Evolving Ecosystem', 'Endowed Permanence', 'Eight Substates']
  ];

  // ── small helpers ─────────────────────────────────────────────────────
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }
  function now() { return (global.performance && performance.now) ? performance.now() : Date.now(); }
  function ease(t) { return t < 0.5 ? 2 * t * t : -1 + (4 - 2 * t) * t; }
  function lerp(a, b, t) { return a + (b - a) * t; }

  function Emitter() { this._h = {}; }
  Emitter.prototype.on = function (ev, fn) { (this._h[ev] = this._h[ev] || []).push(fn); return this; };
  Emitter.prototype.off = function (ev, fn) { var a = this._h[ev]; if (a) this._h[ev] = a.filter(function (f) { return f !== fn; }); return this; };
  Emitter.prototype.emit = function (ev, d) { var a = this._h[ev]; if (a) for (var i = 0; i < a.length; i++) { try { a[i](d); } catch (e) {} } };

  // ══════════════════════════════════════════════════════════════════════
  //  LETTERFORMS — authored strokes in a unit box (x 0..1, y 0..1, y down).
  //  Straight polylines only: the triangulation supplies the curvature.
  // ══════════════════════════════════════════════════════════════════════
  function arcPts(cx, cy, rx, ry, a0, a1, n) {
    var out = [], i; for (i = 0; i <= n; i++) { var a = a0 + (a1 - a0) * (i / n); out.push([cx + Math.cos(a) * rx, cy + Math.sin(a) * ry]); } return out;
  }
  // ── the letterforms ─────────────────────────────────────────────────────
  // These are sampled into meshes, so they are the SHAPE the triangulation
  // inherits: if the strokes are wrong the ghost never resolves into the word.
  // Proportioned against the rendered face rather than the unit box — real sans
  // capitals do not fill their advance. Widths are given as fractions of cap
  // height, close to a grotesque: E ≈ .62, L ≈ .58, S ≈ .62, T ≈ .70,
  // D/R ≈ .70, A/V ≈ .74. Every letter therefore carries a side bearing, and the
  // bowls of D and R are ELLIPTICAL and flattened rather than semicircular —
  // a semicircular bowl is the single thing that most makes a drawn D read as
  // geometric signage instead of type.
  var GLYPH = {
    D: [[[0.18, 0.00], [0.18, 1.00]],
        [[0.18, 0.00], [0.46, 0.00]]
          .concat(arcPts(0.46, 0.50, 0.30, 0.50, -Math.PI / 2, Math.PI / 2, 12))
          .concat([[0.18, 1.00]])],
    E: [[[0.20, 0.00], [0.20, 1.00]],
        [[0.20, 0.00], [0.74, 0.00]],
        [[0.20, 0.50], [0.64, 0.50]],
        [[0.20, 1.00], [0.76, 1.00]]],
    L: [[[0.22, 0.00], [0.22, 1.00]], [[0.22, 1.00], [0.74, 1.00]]],
    T: [[[0.13, 0.00], [0.87, 0.00]], [[0.50, 0.00], [0.50, 1.00]]],
    A: [[[0.50, 0.00], [0.15, 1.00]],
        [[0.50, 0.00], [0.85, 1.00]],
        [[0.27, 0.68], [0.73, 0.68]]],
    V: [[[0.15, 0.00], [0.50, 1.00]], [[0.85, 0.00], [0.50, 1.00]]],
    R: [[[0.19, 0.00], [0.19, 1.00]],
        [[0.19, 0.00], [0.52, 0.00]]
          .concat(arcPts(0.52, 0.28, 0.24, 0.28, -Math.PI / 2, Math.PI / 2, 9))
          .concat([[0.19, 0.56]]),
        [[0.46, 0.56], [0.80, 1.00]]],
    // An S is TWO REVERSED CURVES, and that is the whole letter: the upper bowl
    // opens to the right, the lower bowl opens to the left, and they meet at an
    // inflection in the middle. Sweeping both bowls the same way — which is the
    // easy mistake — produces a C, not an S. So the upper arc runs with
    // DECREASING angle (right → over the top → left) and the lower arc with
    // INCREASING angle (left → under the bottom → right). The lower bowl is a
    // little larger than the upper, as it is in every grotesque, which is what
    // keeps it from reading as a figure 8.
    // The two bowls must MEET at the inflection — measured join gap 0.006 — or
    // the letter renders as two detached hooks. Upper sweeps anticlockwise from
    // the upper right, over the top, down to the middle; lower picks up exactly
    // there and sweeps the other way, out to the right, under, and away left.
    S: [arcPts(0.50, 0.28, 0.26, 0.26, -0.35, -Math.PI * 1.35, 15)
          .concat(arcPts(0.48, 0.74, 0.28, 0.25, -Math.PI * 0.62, Math.PI * 0.88, 15))],
    // bankML's letters. The lower case sits on an x-height of 0.42 (y 0.42 to 1), b and k rising to the cap line;
    // bowls are elliptical like D's, and a is single-storey, as in a grotesque.
    b: [[[0.20, 0.00], [0.20, 1.00]],
        arcPts(0.47, 0.71, 0.27, 0.29, 0, Math.PI * 2, 24)],
    a: [arcPts(0.46, 0.71, 0.26, 0.29, 0, Math.PI * 2, 24),
        [[0.72, 0.42], [0.72, 1.00]]],
    n: [[[0.22, 0.42], [0.22, 1.00]],
        arcPts(0.48, 0.66, 0.26, 0.24, Math.PI, Math.PI * 2, 12).concat([[0.74, 1.00]])],
    k: [[[0.22, 0.00], [0.22, 1.00]],
        [[0.70, 0.42], [0.22, 0.80]],
        [[0.40, 0.66], [0.74, 1.00]]],
    M: [[[0.14, 1.00], [0.14, 0.00], [0.50, 0.62], [0.86, 0.00], [0.86, 1.00]]],
    N: [[[0.18, 1.00], [0.18, 0.00], [0.82, 1.00], [0.82, 0.00]]]
  };


  // Sample a polyline into a RIBBON of points: the centreline plus a rail either
  // side at the stroke half-width. A bare centreline is nearly collinear, so
  // Delaunay yields only slivers and the alpha filter (correctly) deletes them —
  // the letter has to have weight before it can have a mesh.
  function samplePoly(poly, step, w, out) {
    var mid = [], i;
    for (i = 0; i < poly.length - 1; i++) {
      var a = poly[i], b = poly[i + 1], dx = b[0] - a[0], dy = b[1] - a[1], len = Math.hypot(dx, dy);
      var n = Math.max(1, Math.round(len / step));
      for (var k = 0; k < n; k++) mid.push({ x: a[0] + dx * (k / n), y: a[1] + dy * (k / n) });
    }
    var last = poly[poly.length - 1]; mid.push({ x: last[0], y: last[1] });
    for (i = 0; i < mid.length; i++) {
      var p = mid[i], q = mid[Math.min(i + 1, mid.length - 1)], o = mid[Math.max(i - 1, 0)];
      var tx = q.x - o.x, ty = q.y - o.y, tl = Math.hypot(tx, ty) || 1;
      var nx = -ty / tl * w, ny = tx / tl * w;
      out.push({ x: p.x, y: p.y }, { x: p.x + nx, y: p.y + ny }, { x: p.x - nx, y: p.y - ny });
    }
  }

  function dedupe(pts, eps) {
    var out = []; for (var i = 0; i < pts.length; i++) { var ok = true;
      for (var j = 0; j < out.length; j++) if (Math.abs(out[j].x - pts[i].x) < eps && Math.abs(out[j].y - pts[i].y) < eps) { ok = false; break; }
      if (ok) out.push(pts[i]); } return out;
  }

  // ══════════════════════════════════════════════════════════════════════
  //  TRIANGULATION — Bowyer–Watson Delaunay + an alpha filter.
  //  Delaunay maximises the minimum angle (no slivers); the alpha filter drops
  //  triangles whose circumcircle is larger than the sampling scale, which is
  //  what makes the mesh hug the letterform instead of filling its convex hull.
  // ══════════════════════════════════════════════════════════════════════
  function circumcircle(a, b, c) {
    var ax = a.x, ay = a.y, bx = b.x, by = b.y, cx = c.x, cy = c.y;
    var d = 2 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(d) < 1e-12) return null;
    var ux = ((ax * ax + ay * ay) * (by - cy) + (bx * bx + by * by) * (cy - ay) + (cx * cx + cy * cy) * (ay - by)) / d;
    var uy = ((ax * ax + ay * ay) * (cx - bx) + (bx * bx + by * by) * (ax - cx) + (cx * cx + cy * cy) * (bx - ax)) / d;
    return { x: ux, y: uy, r: Math.hypot(ax - ux, ay - uy) };
  }

  function delaunay(pts) {
    var n = pts.length; if (n < 3) return [];
    var minx = Infinity, miny = Infinity, maxx = -Infinity, maxy = -Infinity, i;
    for (i = 0; i < n; i++) { var p = pts[i]; if (p.x < minx) minx = p.x; if (p.y < miny) miny = p.y; if (p.x > maxx) maxx = p.x; if (p.y > maxy) maxy = p.y; }
    var dx = maxx - minx || 1, dy = maxy - miny || 1, dm = Math.max(dx, dy) * 20;
    var mx = (minx + maxx) / 2, my = (miny + maxy) / 2;
    var verts = pts.slice();
    verts.push({ x: mx - dm, y: my - dm }, { x: mx + dm, y: my - dm }, { x: mx, y: my + dm });
    var s0 = n, s1 = n + 1, s2 = n + 2;
    var tris = [{ a: s0, b: s1, c: s2, cc: circumcircle(verts[s0], verts[s1], verts[s2]) }];

    for (i = 0; i < n; i++) {
      var p2 = verts[i], bad = [], keep = [], t, j;
      for (j = 0; j < tris.length; j++) { t = tris[j];
        if (t.cc && Math.hypot(p2.x - t.cc.x, p2.y - t.cc.y) <= t.cc.r + 1e-12) bad.push(t); else keep.push(t); }
      // boundary of the cavity = edges owned by exactly one bad triangle
      var edges = [];
      for (j = 0; j < bad.length; j++) { t = bad[j]; edges.push([t.a, t.b], [t.b, t.c], [t.c, t.a]); }
      for (j = 0; j < edges.length; j++) {
        var e = edges[j], shared = false;
        for (var k = 0; k < edges.length; k++) { if (k === j) continue; var f = edges[k];
          if ((e[0] === f[0] && e[1] === f[1]) || (e[0] === f[1] && e[1] === f[0])) { shared = true; break; } }
        if (!shared) { var cc = circumcircle(verts[e[0]], verts[e[1]], p2); if (cc) keep.push({ a: e[0], b: e[1], c: i, cc: cc }); }
      }
      tris = keep;
    }
    var out = [];
    for (i = 0; i < tris.length; i++) { var tr = tris[i];
      if (tr.a >= n || tr.b >= n || tr.c >= n) continue;              // drop super-triangle fans
      out.push({ a: tr.a, b: tr.b, c: tr.c, r: tr.cc ? tr.cc.r : 0 });
    }
    return out;
  }

  // alpha filter — keep only triangles at the sampling scale (the letterform)
  function alphaFilter(tris, alpha) {
    var out = []; for (var i = 0; i < tris.length; i++) if (tris[i].r <= alpha) out.push(tris[i]); return out;
  }

  // Build one letter: ribbon-sampled points, Delaunay, alpha-filtered.
  // alpha is tied to the stroke width, so triangles spanning the counter (the gap
  // inside a D, between the arms of an E) exceed it and are dropped — that is what
  // keeps the mesh on the letterform instead of filling its convex hull.
  function buildGlyph(ch, step, width) {
    var polys = GLYPH[ch]; if (!polys) return null;
    var w = width == null ? 0.070 : width;
    var pts = []; for (var i = 0; i < polys.length; i++) samplePoly(polys[i], step, w, pts);
    pts = dedupe(pts, Math.min(step, w) * 0.40);
    var tris = alphaFilter(delaunay(pts), w * 1.45);
    return { pts: pts, tris: tris, step: step, w: w };
  }

  // ── the hull: which edges are the FORM, and which are only scaffold ──────
  // A boundary edge belongs to exactly one triangle; an interior edge is shared
  // by two. That single fact separates the letter's finished outline from the
  // lattice that produced it, and it is what lets maturity read as RESOLUTION
  // rather than as more mesh: as a letter completes, the scaffold recedes and
  // the form it was holding up is what remains. Cached on the mesh, so it is
  // computed once per tier and never per frame.
  // theme colours arrive as css strings; a gradient stop wants the channels
  function rgbOf(c) {
    if (!c) return '34,211,238';
    var m = /rgba?\(([^)]+)\)/.exec(c);
    if (m) return m[1].split(',').slice(0, 3).map(function (x) { return Math.round(parseFloat(x)); }).join(',');
    m = /^#([0-9a-f]{6})$/i.exec(c.trim());
    if (m) { var n = parseInt(m[1], 16); return [(n >> 16) & 255, (n >> 8) & 255, n & 255].join(','); }
    m = /^#([0-9a-f]{3})$/i.exec(c.trim());
    if (m) { var h = m[1]; return [h[0], h[1], h[2]].map(function (x) { return parseInt(x + x, 16); }).join(','); }
    return '34,211,238';
  }

  function hullOf(mesh) {
    if (mesh._hull) return mesh._hull;
    var seen = {}, t, i, k, e;
    function key(a, b) { return a < b ? a + ':' + b : b + ':' + a; }
    for (i = 0; i < mesh.tris.length; i++) {
      t = mesh.tris[i];
      var es = [[t.a, t.b], [t.b, t.c], [t.c, t.a]];
      for (k = 0; k < 3; k++) { e = key(es[k][0], es[k][1]); seen[e] = (seen[e] || 0) + 1; }
    }
    var hull = [], onHull = {};
    for (e in seen) if (seen[e] === 1) {
      var ab = e.split(':');
      hull.push([+ab[0], +ab[1]]);
      onHull[+ab[0]] = 1; onHull[+ab[1]] = 1;
    }
    mesh._hull = { edges: hull, vertex: onHull };
    return mesh._hull;
  }

  // Subdivision — Steiner points at the centroids of the current triangles, then
  // re-triangulate. Each call makes the mesh strictly finer (ongesture reaction).
  function subdivide(g, alphaMul) {
    if (!g || !g.tris.length) return g;
    var pts = g.pts.slice(), i;
    for (i = 0; i < g.tris.length; i++) { var t = g.tris[i], a = g.pts[t.a], b = g.pts[t.b], c = g.pts[t.c];
      if (!a || !b || !c) continue;
      pts.push({ x: (a.x + b.x + c.x) / 3, y: (a.y + b.y + c.y) / 3 }); }
    pts = dedupe(pts, (g.w || g.step) * 0.22);
    var tris = alphaFilter(delaunay(pts), (g.w || g.step) * (alphaMul || 1.30));
    return { pts: pts, tris: tris, step: g.step * 0.62, w: (g.w || g.step) * 0.72 };
  }

  // ══════════════════════════════════════════════════════════════════════
  //  Field
  // ══════════════════════════════════════════════════════════════════════
  var PHASES = ['void', 'point', 'three', 'triangle', 'sierpinski', 'scatter', 'letters', 'settle', 'live'];
  var GESTURE_LETTER = { jawOpen: 0, smile: 4, browsUp: 3, eyebrowLift: 7, shoulderShrug: 9 };

  /* The face arrives as a MouseEvent (DVDirector projects it that way), and this module bound only
   * pointer events — so voice and face reached it not at all. echoOf() mirrors an existing pointer
   * handler onto its mouse counterpart, de-duplicated against real pointer events so a physical mouse
   * cannot fire it twice. Falls back to a no-op when the ladder is not loaded. */
  function echoOf(fn) {
    var PI = global.DVParticipantInput;
    return (PI && PI.echo) ? PI.echo(fn) : fn;
  }

  function Field(canvas, opts) {
    Emitter.call(this); opts = opts || {};
    this.canvas = typeof canvas === 'string' ? doc.querySelector(canvas) : canvas;
    if (!this.canvas) throw new Error('DVDeltaverse: canvas not found');
    this.ctx = this.canvas.getContext('2d');
    this.opts = opts;
    // the word keeps its case where a letterform of that case exists (bankML's b, a, n, k); otherwise capitals
    this.word = (opts.word || WORD).split('').map(function (c) { return GLYPH[c] ? c : c.toUpperCase(); }).join('');
    this.reduceMotion = global.matchMedia ? matchMedia('(prefers-reduced-motion: reduce)').matches : false;
    this.demo = opts.demo !== false;
    this.scale = opts.scale || 1;
    this.depth = opts.depth == null ? 0.55 : opts.depth;

    this._raf = 0; this._last = 0; this._hidden = false; this._t0 = now();
    this.phase = this.reduceMotion ? 8 : 0; this.phaseT = 0;
    this.cam = { yaw: 0, pitch: 0, dolly: 1, tYaw: 0, tPitch: 0 };
    this.ptr = { x: -1, y: -1, inside: false };
    this.hover = -1;
    this.senses = null; this.freq = null;
    this.energy = { level: 0, bands: [0, 0, 0, 0], peak: 0, inflection: 0, ripple: -1, rippleT: 0, face: 0 };
    this.sweep = { i: -1, t: 0, on: false };
    this.inView = true;
    this._built = false;
    this._bound = {};
  }
  Field.prototype = Object.create(Emitter.prototype);
  Field.prototype.constructor = Field;

  Field.prototype._build = function () {
    var step = 0.085, self = this;
    var acr = this.opts.acronym || ACRONYM;
    this.letters = [];
    for (var i = 0; i < this.word.length; i++) {
      var ch = this.word[i], g = buildGlyph(ch, step);
      if (!g) continue;
      this.letters.push({
        ch: ch, i: i, triad: (acr[i] || []).slice(), face: 0, base: g, mesh: g, sub: 0, subAt: 0,
        // ── maturity: the slow, permanent build ──────────────────────────
        // Separate from `sub`, which is the gesture's transient flare and snaps
        // back. `mat` only ever climbs, and it climbs SLOWLY: a letter that has
        // been attended to accretes structure and keeps it, so the mark a
        // visitor returns to is further built than the one they left.
        mat: 0, ref: 0, tier: 0, tiers: [g], shimmer: Math.random() * 6.283,
        charge: { hover: 0, view: 0, gesture: 0, heard: 0 },
        seen: 0, born: 0, flash: 0, band: (i / this.word.length * 4) | 0,
        proj: null, bbox: null
      });
    }
    this.n = this.letters.length;
    this._built = true;
    // startup: every glyph vertex gets a scatter origin on a ring (the CRT dots)
    this._scatter = [];
    for (var L = 0; L < this.n; L++) { var pts = this.letters[L].base.pts, arr = [];
      for (var k = 0; k < pts.length; k++) { var a = (k / pts.length) * Math.PI * 2 + L; arr.push({ a: a, r: 0.55 + (k % 5) * 0.06 }); }
      this._scatter.push(arr); }
    return self;
  };

  Field.prototype._resize = function () {
    // opts.maxDpr caps the backing store (default 2); a phone passes less so its GPU is not drawing 4× pixels
    var d = Math.min(global.devicePixelRatio || 1, this.opts.maxDpr || 2);
    this.canvas.width = (this.canvas.clientWidth || global.innerWidth) * d;
    this.canvas.height = (this.canvas.clientHeight || global.innerHeight) * d;
    this.dpr = d;
  };

  // ── participant: pointer ───────────────────────────────────────────────
  Field.prototype._wirePointer = function () {
    var self = this;
    this._bound.move = function (ev) {
      var r = self.canvas.getBoundingClientRect();
      self.ptr.x = ev.clientX - r.left; self.ptr.y = ev.clientY - r.top;
      self.ptr.inside = self.ptr.x >= 0 && self.ptr.y >= 0 && self.ptr.x <= r.width && self.ptr.y <= r.height;
      self.cam.tYaw = (self.ptr.x / (r.width || 1) - 0.5) * 0.5;
      self.cam.tPitch = (self.ptr.y / (r.height || 1) - 0.5) * 0.28;
    };
    this._bound.leave = function () { self.ptr.inside = false; self.ptr.x = self.ptr.y = -1; self.cam.tYaw = 0; self.cam.tPitch = 0; };
    global.addEventListener('pointermove', this._bound.move, { passive: true });
    global.addEventListener('mousemove', echoOf(this._bound.move), { passive: true });
    global.addEventListener('pointerleave', this._bound.leave, { passive: true });
    global.addEventListener('mouseleave', echoOf(this._bound.leave), { passive: true });
  };

  // ── participant: onview ───────────────────────────────────────────────
  Field.prototype._wireView = function () {
    var self = this;
    if (!global.IntersectionObserver) return;
    this._io = new IntersectionObserver(function (es) {
      for (var i = 0; i < es.length; i++) {
        self.inView = es[i].isIntersecting;
        if (self.inView) { self.sweep.on = true; self.sweep.i = 0; self.sweep.t = now(); self.emit('view', { inView: true }); }
        else self.emit('view', { inView: false });
      }
    }, { threshold: 0.15 });
    this._io.observe(this.canvas);
  };

  // ── participant: onheard + ongesture ──────────────────────────────────
  Field.prototype.attachSenses = function (s) {
    var self = this; this.senses = s || null; if (!s || !s.on) return this;
    s.on('peak', function (d) {
      self.energy.ripple = 0; self.energy.rippleT = now();
      self.emit('peak', d || null);
    });
    s.on('gesture', function (g) {
      if (!g || !g.name) return;
      var idx = GESTURE_LETTER[g.name];
      if (idx == null) idx = (self.hover >= 0 ? self.hover : (Math.random() * self.n) | 0);
      self._gesture(idx, g.name);
    });
    s.on('lean', function (d) { if (d) self.energy.face = clamp((d.engagement || 0), 0, 1); });
    return this;
  };
  Field.prototype.attachFrequency = function (fs) { this.freq = fs || null; return this; };

  // What a letter currently says: the triad, plus which of its three faces is up.
  Field.prototype._read = function (L, via) {
    if (!L) return null;
    return { letter: L.ch, index: L.i, via: via || null,
             triad: L.triad.slice(), face: L.face, reads: L.triad[L.face] || '' };
  };

  // a gesture makes the letter's mesh more advanced (Steiner subdivision), capped
  Field.prototype._gesture = function (idx, name) {
    var L = this.letters[idx % this.n]; if (!L) return this;
    L.charge.gesture = 1; L.flash = 1; L.face = 1;               // expression shows THAT
    if (L.sub < 2) { L.mesh = subdivide(L.mesh); L.sub++; L.subAt = now(); }
    var d = this._read(L, 'gesture:' + (name || '?'));
    d.name = name || null; d.subdivision = L.sub; d.triangles = L.mesh.tris.length;
    this.emit('gesture', d); this.emit('letter', d);
    return this;
  };

  // ── public knobs ──────────────────────────────────────────────────────
  Field.prototype.charge = function (i, amt) { var L = this.letters[i]; if (L) L.charge.hover = clamp(amt == null ? 1 : amt, 0, 1); return this; };
  Field.prototype.pulse = function (n) { this.energy.ripple = 0; this.energy.rippleT = now(); this.energy.peak = clamp((n || 1) * 0.5, 0, 1); return this; };
  Field.prototype.replay = function () { this.phase = 0; this.phaseT = now(); for (var i = 0; i < this.n; i++) { var L = this.letters[i]; L.born = 0; L.mesh = L.base; L.sub = 0; } return this; };
  Field.prototype.zoom = function (d) { this.cam.dolly = clamp(this.cam.dolly - (d || 0) * 0.12, 0.6, 2.0); return this; };

  // ── theme ─────────────────────────────────────────────────────────────
  Field.prototype._theme = function () {
    var cs = global.getComputedStyle ? getComputedStyle(doc.documentElement) : null;
    function tok(name, fb) { if (!cs) return fb; var v = cs.getPropertyValue(name); return (v && v.trim()) || fb; }
    return {
      ink: tok('--dv-ink', '#e9f2ff'),
      dim: tok('--dv-ink-dim', 'rgba(200,220,255,.55)'),
      cyan: tok('--dv-cyan', '#56CCF2'),
      gold: tok('--dv-gold', '#F2C94C'),
      electric: tok('--dv-electric', '#2F80ED'),
      magenta: tok('--dv-magenta', '#BB6BD9')
    };
  };

  // ── the 3D placement: a bent ribbon, perspective-projected ────────────
  Field.prototype._project = function (W, H) {
    var cam = this.cam, dpr = this.dpr, unit = Math.min(W, H);
    var spread = W * 0.86 / cam.dolly;
    var cx = W / 2, cy = H / 2;
    var f = unit * 1.9;
    var gw = spread / Math.max(1, this.n), gh = gw * 1.35 * this.scale;
    var cy_ = Math.cos(cam.pitch), sy_ = Math.sin(cam.pitch);
    var cyw = Math.cos(cam.yaw), syw = Math.sin(cam.yaw);
    var self = this;

    function proj(x, y, z) {
      var x1 = x * cyw - z * syw, z1 = x * syw + z * cyw;      // yaw
      var y2 = y * cy_ - z1 * sy_, z2 = y * sy_ + z1 * cy_;    // pitch
      var p = f / (f + z2 + unit * 0.8);
      return { x: cx + x1 * p, y: cy + y2 * p, p: p, z: z2 };
    }
    this._proj = proj;

    for (var i = 0; i < this.n; i++) {
      var L = this.letters[i], u = this.n > 1 ? (i / (this.n - 1) - 0.5) : 0;
      // the ribbon bends toward the participant at its ends; letters ride a slight helix
      var lx = u * spread, lz = -Math.cos(u * Math.PI) * unit * this.depth * 0.5;
      var ly = Math.sin(u * Math.PI * 2) * unit * 0.012;
      var breath = Math.sin((now() - this._t0) / 1000 * 0.7 + i * 0.5) * 0.5 + 0.5;
      var ch = L.charge, lift = (ch.hover * 1.0 + ch.gesture * 0.8 + ch.heard * 0.6 + ch.view * 0.4);
      ly -= lift * unit * 0.035;
      var s = gh * (0.94 + 0.06 * breath + lift * 0.10);
      L.origin = { x: lx, y: ly, z: lz, s: s, gw: gw };
      L.p3 = proj(lx, ly, lz);
      // projected bbox for hover pick
      var hw = gw * 0.44 * L.p3.p, hh = s * 0.62 * L.p3.p;
      L.bbox = { x0: L.p3.x - hw, x1: L.p3.x + hw, y0: L.p3.y - hh, y1: L.p3.y + hh };
    }
    return { proj: proj, unit: unit, gw: gw };
  };

  // vertex → screen, in the letter's own local frame
  Field.prototype._vert = function (L, p, geo) {
    var o = L.origin;
    var x = o.x + (p.x - 0.5) * o.gw * 0.86, y = o.y + (p.y - 0.5) * o.s, z = o.z + (p.y - 0.5) * o.s * 0.10;
    return this._proj(x, y, z);
  };

  // ── the frame ─────────────────────────────────────────────────────────
  Field.prototype._draw = function (nowT) {
    var self = this;
    this._raf = requestAnimationFrame(function (n) { self._draw(n); });
    if (this._hidden) return;
    if (this._last && nowT - this._last < 1000 / 30) return;
    var dt = this._last ? (nowT - this._last) / 1000 : 0.033; this._last = nowT;
    // ── the build is self-limiting ───────────────────────────────────────
    // Each tier roughly triples the triangle count (152 → 452 → 1290 → 3685 per
    // letter), so the full word at tier 3 is ~31k triangles. That is comfortable
    // on a desktop and marginal on a mid-range phone. Rather than guessing the
    // device, the mark WATCHES ITS OWN FRAME COST: complexity only advances while
    // there is measured headroom. A slow device simply matures more slowly and
    // stops where it can still hold 30fps — it never regresses, and it never
    // stutters to prove a point.
    if (this._frameEMA == null) this._frameEMA = dt;
    this._frameEMA = this._frameEMA * 0.92 + dt * 0.08;
    if (this._tierCap == null) { this._tierCap = 1; this._capT = 0; }   // start conservative, earn the rest
    // Headroom must be SUSTAINED, not momentary: the EMA needs time to mean
    // anything, and one fast frame after load is not evidence of a fast device.
    this._capT += dt;
    if (this._capT > 3) {
      this._capT = 0;
      if (this._frameEMA < 0.026 && this._tierCap < 3) this._tierCap++;
      else if (this._frameEMA > 0.040 && this._tierCap > 0) this._tierCap--;
    }

    var ctx = this.ctx, W = this.canvas.width, H = this.canvas.height, dpr = this.dpr || 1;
    var th = this._theme(), t = (nowT - this._t0) / 1000;

    // ── energy: senses first, ambient tide second ──
    var E = this.energy;
    if (this.senses && this.senses.state && this.senses.state.audio && this.senses.state.audio.active) {
      var a = this.senses.state.audio;
      E.level = lerp(E.level, a.level || 0, 0.25);
      E.inflection = a.inflection || 0;
      for (var b = 0; b < 4; b++) E.bands[b] = lerp(E.bands[b], (a.bands && a.bands[b]) || 0, 0.3);
    } else if (this.freq && this.freq.bands) {
      if (this.freq.update) this.freq.update(dt);
      var fb = this.freq.bands() || [0, 0, 0, 0];
      for (var b2 = 0; b2 < 4; b2++) E.bands[b2] = lerp(E.bands[b2], fb[b2] || 0, 0.2);
      E.level = lerp(E.level, this.freq.energy ? this.freq.energy() : 0, 0.2);
    } else if (this.demo) {
      for (var b3 = 0; b3 < 4; b3++) E.bands[b3] = 0.35 + 0.35 * Math.sin(t * (0.7 + b3 * 0.31) + b3);
      E.level = 0.25 + 0.2 * Math.sin(t * 0.8);
    }
    if (this.senses && this.senses.state && this.senses.state.face && this.senses.state.face.present) {
      E.face = lerp(E.face, this.senses.state.face.proximity || 0, 0.15);
    }
    E.peak *= 0.92;

    this.cam.yaw = lerp(this.cam.yaw, this.cam.tYaw + E.inflection * 0.06, 0.08);
    this.cam.pitch = lerp(this.cam.pitch, this.cam.tPitch - E.face * 0.10, 0.08);

    this._resizeIfNeeded();
    var geo = this._project(W, H);

    // ── hover pick (onhover) ──
    var hv = -1;
    if (this.ptr.inside) { var px = this.ptr.x * dpr, py = this.ptr.y * dpr;
      for (var i = 0; i < this.n; i++) { var bb = this.letters[i].bbox;
        if (bb && px >= bb.x0 && px <= bb.x1 && py >= bb.y0 && py <= bb.y1) { hv = i; break; } } }
    if (hv !== this.hover) { this.hover = hv;
      if (hv >= 0) this.letters[hv].face = 0;                    // pointer shows THIS
      var hd = hv >= 0 ? this._read(this.letters[hv], 'hover') : null;
      this.emit('letter', hd); this.emit('hover', hd); }

    // ── the reading sweep (onview) ──
    if (this.sweep.on && this.phase >= 8) {
      var per = 430 / (this.pace || 1);      // was 190 — a letter at a time, readable
      var k = Math.floor((nowT - this.sweep.t) / per);
      if (k >= 0 && k !== this.sweep.i) { this.sweep.i = k;   // k < 0 when the frame clock trails the sweep's start
        if (k >= this.n) { this.sweep.on = false; }
        else { var SL = this.letters[k]; SL.charge.view = 1; SL.seen = 1;
               SL.face = (SL.face + 1) % 3;                      // attention cycles the faces
               this.emit('letter', this._read(SL, 'view')); } }
    }

    // ── ripple (onheard peak) ──
    var rip = -1;
    if (E.ripple >= 0) { var age = (nowT - E.rippleT) / 1000; rip = age * 7.5; if (rip > this.n + 2) E.ripple = -1; }

    // ── per-letter charge integration ──
    for (var L2 = 0; L2 < this.n; L2++) {
      var L = this.letters[L2], c = L.charge;
      c.hover = lerp(c.hover, this.hover === L2 ? 1 : 0, this.hover === L2 ? 0.35 : 0.08);
      c.view *= 0.965;
      c.gesture *= 0.972;
      var band = E.bands[L.band] || 0;
      c.heard = lerp(c.heard, clamp(band * 1.15, 0, 1), 0.22);
      if (rip >= 0 && Math.abs(rip - L2) < 0.9) { c.heard = 1;
        if (L.face !== 2) { L.face = 2; this.emit('letter', this._read(L, 'heard')); } }  // voice shows THE OTHER THING
      L.flash *= 0.90;
      // a subdivided letter relaxes back to its TIER mesh once the expression fades —
      // the gesture's flare is temporary, the maturity beneath it is not
      if (L.sub > 0 && c.gesture < 0.06 && nowT - L.subAt > 4200) { L.mesh = L.tiers[L.tier]; L.sub = 0; }

      // ── the slow build ──────────────────────────────────────────────────
      // Attention feeds it, and a faint ambient term feeds it even unattended, so
      // the mark is always very slowly becoming more itself. GAIN is deliberately
      // small: a letter under steady attention takes about half a minute to earn
      // its next tier, which is what makes the accretion something you watch
      // rather than something you trigger.
      var attn = clamp(c.hover * 1.0 + c.gesture * 0.7 + c.heard * 0.5 + c.view * 0.3, 0, 1);
      // per SECOND, not per frame: the build must take the same wall-clock time
      // on a 30fps phone as on a 120Hz desktop, or "slow and steady" is a lie
      L.mat = clamp(L.mat + (attn * 0.055 + 0.0035) * dt, 0, 1);
      // tiers cross at golden intervals — 1−1/φ², 1/φ, 1−1/φ⁴ — so each stage of
      // complexity lasts longer than the last and the build never feels stepped
      // ── refinement past the last tier ────────────────────────────────────
      // Subdivision stops at tier 3 — more triangles past that is cost without
      // form. But improvement should not stop with it, so once a letter is fully
      // matured a second, much slower integral begins: refinement. It buys no new
      // geometry at all. It buys PRECISION — the hull tightens, its weight evens
      // out, the corner nodes sharpen and the shimmer narrows toward a steady
      // line. Where maturity is the letter being built, refinement is the same
      // letter being finished, and it keeps finishing for as long as it is
      // attended to. ~4 minutes of attention to run its course, and it persists.
      if (this.refineOn !== false && L.mat >= 1) L.ref = Math.min(1, (L.ref || 0) + (attn * 0.004 + 0.0002) * dt);
      var want = L.mat >= 0.854 ? 3 : L.mat >= 0.618 ? 2 : L.mat >= 0.382 ? 1 : 0;
      if (want > this._tierCap) want = this._tierCap;
      if (want > L.tier && L.tier < 3) {
        L.tier = want;
        if (!L.tiers[L.tier]) L.tiers[L.tier] = subdivide(L.tiers[L.tier - 1]);
        if (L.sub === 0) L.mesh = L.tiers[L.tier];
        L.flash = Math.max(L.flash, 0.55);          // the moment structure is earned
      }
    }

    // ── paint ──
    ctx.clearRect(0, 0, W, H);
    ctx.globalCompositeOperation = 'source-over';

    var ph = this._phase(nowT, geo);

    if (ph.stage >= 5) {
      for (var d = 0; d < this.n; d++) this._drawLetter(ctx, this.letters[d], th, geo, ph, dpr, nowT);
      if (ph.stage >= 8) this._drawCaption(ctx, th, dpr, W, H);
    } else {
      this._drawGenesis(ctx, th, geo, ph, dpr, W, H, t);
    }
  };

  // The triad of the loudest letter, read out under the mark. The face that is
  // up is the one the participant's own action selected; the other two sit dim
  // beside it, so the letter always shows that it holds three.
  Field.prototype._drawCaption = function (ctx, th, dpr, W, H) {
    var best = null, bh = 0.30, i;
    for (i = 0; i < this.n; i++) { var L = this.letters[i], c = L.charge;
      var h = c.hover * 1.0 + c.gesture * 0.9 + c.heard * 0.5 + c.view * 0.7;
      if (h > bh) { bh = h; best = L; } }
    if (!best || !best.triad.length) return;
    var alpha = clamp((bh - 0.30) * 1.6, 0, 1);
    var y = H * 0.5 + Math.min(W, H) * 0.30, size = Math.max(11, Math.min(W, H) * 0.021);
    ctx.save();
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.font = '600 ' + size + 'px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    ctx.globalAlpha = alpha; ctx.fillStyle = th.gold;
    ctx.fillText(best.ch + ' · ' + (best.triad[best.face] || ''), W / 2, y);
    ctx.font = '400 ' + (size * 0.76) + 'px ui-monospace,SFMono-Regular,Menlo,Consolas,monospace';
    ctx.fillStyle = th.dim; ctx.globalAlpha = alpha * 0.55;
    var others = [];
    for (i = 0; i < best.triad.length; i++) if (i !== best.face) others.push(best.triad[i]);
    ctx.fillText(others.join('   ·   '), W / 2, y + size * 1.5);
    ctx.restore();
  };

  Field.prototype._resizeIfNeeded = function () {
    var w = (this.canvas.clientWidth || global.innerWidth) * (this.dpr || 1);
    if (Math.abs(w - this.canvas.width) > 2) this._resize();
  };

  // ── startup phase clock ───────────────────────────────────────────────
  // The letters phase was 1900ms for ten letters — 190ms each, which is faster
  // than the eye can settle on a form before the next arrives. At 5600ms each
  // letter gets 560ms: long enough to be READ as it lands rather than merely
  // seen to appear. The genesis phases before it are lengthened in proportion,
  // so the whole sequence keeps its shape and simply breathes.
  var PHASE_MS = [700, 1000, 1000, 1400, 2200, 1700, 5600, 1100];
  Field.prototype._phase = function (nowT, geo) {
    if (this.reduceMotion) return { stage: 8, k: 1, letterK: 1 };
    if (!this.phaseT) this.phaseT = nowT;
    var s = this.phase, dur = (PHASE_MS[s] || 0) / (this.pace || 1);
    if (s < 8) { var k = clamp((nowT - this.phaseT) / dur, 0, 1);
      if (k >= 1) { this.phase++; this.phaseT = nowT; this.emit('startup', { phase: PHASES[this.phase] || 'live', index: this.phase });
        if (this.phase === 8) this.emit('ready', { word: this.word }); }
      return { stage: s, k: k, letterK: s === 6 ? k : (s > 6 ? 1 : 0) };
    }
    return { stage: 8, k: 1, letterK: 1 };
  };

  // ── phases 0..4 — the genesis figure (point → three → triangle → Sierpinski) ──
  Field.prototype._drawGenesis = function (ctx, th, geo, ph, dpr, W, H, t) {
    var cx = W / 2, cy = H / 2, R = Math.min(W, H) * 0.17, s = ph.stage, k = ph.k;
    ctx.save(); ctx.lineWidth = Math.max(1, 1.2 * dpr); ctx.strokeStyle = th.cyan; ctx.fillStyle = th.ink;
    function dot(x, y, r) { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); }
    var A = [], i;
    for (i = 0; i < 3; i++) { var a = -Math.PI / 2 + i * Math.PI * 2 / 3; A.push({ x: cx + Math.cos(a) * R, y: cy + Math.sin(a) * R }); }

    if (s === 0) { ctx.globalAlpha = k; dot(cx, cy, 2.2 * dpr); }
    else if (s === 1) { for (i = 0; i < 3; i++) { ctx.globalAlpha = clamp(k * 3 - i, 0, 1);
        dot(lerp(cx, A[i].x, ease(clamp(k * 1.4 - i * 0.15, 0, 1))), lerp(cy, A[i].y, ease(clamp(k * 1.4 - i * 0.15, 0, 1))), 2.2 * dpr); } }
    else if (s === 2) { ctx.globalAlpha = 1; for (i = 0; i < 3; i++) dot(A[i].x, A[i].y, 2.2 * dpr);
      ctx.globalAlpha = k; ctx.beginPath(); ctx.moveTo(A[0].x, A[0].y);
      for (i = 1; i < 3; i++) ctx.lineTo(A[i].x, A[i].y); ctx.closePath(); ctx.stroke(); }
    else if (s === 3 || s === 4) {
      ctx.globalAlpha = 1; ctx.beginPath(); ctx.moveTo(A[0].x, A[0].y);
      for (i = 1; i < 3; i++) ctx.lineTo(A[i].x, A[i].y); ctx.closePath(); ctx.stroke();
      var depth = s === 3 ? Math.floor(k * 2) : 1 + Math.floor(k * 2.99);
      ctx.strokeStyle = th.electric; ctx.globalAlpha = 0.85;
      (function sier(p0, p1, p2, d) {
        if (d <= 0) return;
        var m01 = { x: (p0.x + p1.x) / 2, y: (p0.y + p1.y) / 2 }, m12 = { x: (p1.x + p2.x) / 2, y: (p1.y + p2.y) / 2 }, m20 = { x: (p2.x + p0.x) / 2, y: (p2.y + p0.y) / 2 };
        ctx.beginPath(); ctx.moveTo(m01.x, m01.y); ctx.lineTo(m12.x, m12.y); ctx.lineTo(m20.x, m20.y); ctx.closePath(); ctx.stroke();
        sier(p0, m01, m20, d - 1); sier(m01, p1, m12, d - 1); sier(m20, m12, p2, d - 1);
      })(A[0], A[1], A[2], depth);
    }
    else if (s === 5) {
      // the scatter: every glyph vertex flies from the ring toward its letter
      ctx.globalAlpha = 1; ctx.fillStyle = th.cyan;
      for (var Li = 0; Li < this.n; Li++) { var L = this.letters[Li], sc = this._scatter[Li];
        for (var v = 0; v < L.base.pts.length; v += 2) { var o = sc[v], p = L.base.pts[v];
          var tgt = this._vert(L, p, geo), rr = Math.min(W, H) * o.r;
          var ox = W / 2 + Math.cos(o.a + t * 0.4) * rr, oy = H / 2 + Math.sin(o.a + t * 0.4) * rr * 0.6;
          var kk = ease(clamp(k * 1.5 - (Li / this.n) * 0.35, 0, 1));
          dot(lerp(ox, tgt.x, kk), lerp(oy, tgt.y, kk), 1.4 * dpr); } }
    }
    ctx.restore();
  };

  // ── a letter: its triangulated mesh, lit by its four charges ──────────
  Field.prototype._drawLetter = function (ctx, L, th, geo, ph, dpr, nowT) {
    var mesh = L.mesh, pts = mesh.pts, tris = mesh.tris, i;
    // phase 6 reveals letters left to right
    var reveal = 1;
    if (ph.stage === 6) { var per = 1 / this.n; reveal = clamp((ph.letterK - L.i * per) / per, 0, 1); if (reveal <= 0) return; }
    var c = L.charge;
    var heat = clamp(c.hover * 1.0 + c.gesture * 0.85 + c.heard * 0.55 + c.view * 0.65, 0, 1.4);
    var alive = clamp(0.16 + heat * 0.84, 0, 1);

    // project every vertex once
    var P = new Array(pts.length);
    for (i = 0; i < pts.length; i++) P[i] = this._vert(L, pts[i], geo);

    // Filled triangles — bucketed into a few paths and filled once each. A fill
    // per triangle is ~1300 calls a frame across the mark, which is exactly the
    // kind of per-frame cost that kills software-rendered and mobile frames.
    // Idle letters skip the fill entirely and read as pure wireframe.
    ctx.save();
    if (heat > 0.04) {
      var BUCKETS = 4, paths = [], bi;
      for (bi = 0; bi < BUCKETS; bi++) paths.push(null);
      for (i = 0; i < tris.length; i++) {
        var t = tris[i], a = P[t.a], b = P[t.b], cc = P[t.c];
        if (!a || !b || !cc) continue;
        var dep = (a.p + b.p + cc.p) / 3;
        var shimmer = 0.5 + 0.5 * Math.sin(nowT / 420 + t.a * 0.7 + L.i);
        var fill = (0.05 + heat * 0.28 * (0.6 + 0.4 * shimmer)) * dep;
        var q = clamp((fill * BUCKETS / 0.34) | 0, 0, BUCKETS - 1);
        if (!paths[q]) paths[q] = [];
        paths[q].push(a, b, cc);
      }
      ctx.fillStyle = heat > 0.75 ? th.gold : (c.heard > c.hover ? th.electric : th.cyan);
      for (bi = 0; bi < BUCKETS; bi++) {
        var arr = paths[bi]; if (!arr || !arr.length) continue;
        ctx.globalAlpha = clamp(((bi + 0.5) / BUCKETS) * 0.34 * reveal, 0, 1);
        ctx.beginPath();
        for (i = 0; i < arr.length; i += 3) { ctx.moveTo(arr[i].x, arr[i].y); ctx.lineTo(arr[i + 1].x, arr[i + 1].y); ctx.lineTo(arr[i + 2].x, arr[i + 2].y); ctx.closePath(); }
        ctx.fill();
      }
    }
    // ── the scaffolding, thickening ──────────────────────────────────────
    // Maturity is structural, so it reads as STRUCTURE: the struts gain body,
    // the mesh gains opacity, and the whole letter settles from a sketch into a
    // built thing. heat still spikes with attention — the two are independent,
    // so a mature letter at rest is heavy and dim rather than bright and thin.
    var mat = L.mat || 0;
    // a slow light travels the struts, one letter out of phase with the next.
    // 0.45 rad/s: below the rate at which the eye reads it as animation, which
    // is what makes it hold attention instead of asking for it.
    var shim = 0.5 + 0.5 * Math.sin(nowT / 1000 * 0.45 + (L.shimmer || 0));

    // ── completion: the scaffold recedes so the form can arrive ─────────────
    // The mesh underneath keeps getting denser — tier 3 is 24× the triangles of
    // tier 0 — but density is not elegance. So the INTERIOR is drawn back as
    // maturity rises while the HULL is drawn up: what the eye is given is a
    // letter resolving from a sketch into a finished edge, with the structure
    // that achieved it still there, quieter, underneath. Complexity increases;
    // what is asserted decreases. That is the whole idea.
    var hull = hullOf(mesh);
    var ref = L.ref || 0;                            // 0..1, only after full maturity
    var interiorFade = (1 - mat * 0.72) * (1 - ref * 0.45);   // and quieter still as it refines
    ctx.lineWidth = Math.max(0.5, (0.5 + heat * 0.9) * (1 - mat * 0.35) * dpr);
    ctx.strokeStyle = heat > 0.6 ? th.gold : th.cyan;
    ctx.globalAlpha = clamp((0.20 + alive * 0.62) * interiorFade * reveal, 0, 1);
    ctx.beginPath();
    for (i = 0; i < tris.length; i++) { var t2 = tris[i], a2 = P[t2.a], b2 = P[t2.b], c2 = P[t2.c];
      if (!a2 || !b2 || !c2) continue;
      ctx.moveTo(a2.x, a2.y); ctx.lineTo(b2.x, b2.y); ctx.lineTo(c2.x, c2.y); ctx.closePath(); }
    ctx.stroke();

    // ── the hull: the finished edge, arriving as the scaffold withdraws ──────
    // One continuous stroke over the boundary only. It is weightless at mat 0 and
    // the strongest line in the letter at mat 1, so the letter does not become
    // busier as it completes — it becomes DEFINITE. A whisper of the shimmer runs
    // it, enough to say the edge is alive without asking to be watched.
    if (mat > 0.01 && hull.edges.length) {
      // ── the shimmer is a GRADIENT that travels ─────────────────────────
      // Three versions of this have now been wrong in instructive ways. One sine
      // over the whole letter was a PULSE — the outline breathed, nothing moved.
      // Eleven discrete bands did travel, but banding is visible as banding: the
      // crest arrived in steps. What light actually does along an edge is a
      // CONTINUOUS gradient with a bright core, so that is what this is: one
      // canvas gradient laid along the letter's own diagonal, its crest sliding,
      // stroked in a single pass.
      //
      // Sampled at 9 stops rather than assembled by hand, so the stops are always
      // ordered and in range — a gradient with an out-of-order stop throws, and
      // one built from hand-placed crest offsets wraps badly at the ends.
      // A wide dim bloom goes down first and the tight bright core over it, which
      // is what makes the run feel lit rather than merely lighter.
      ctx.lineJoin = 'round'; ctx.lineCap = 'round';

      var base = mat * (0.34 + ref * 0.16) * reveal;
      var amp  = (this.shimmerOn === false) ? 0 : (0.66 - ref * 0.18) * mat * reveal;
      var bb2  = L.bbox;

      var strokeHull = function (w, alphaMul, style) {
        ctx.strokeStyle = style;
        ctx.lineWidth = Math.max(0.7, w);
        ctx.globalAlpha = clamp(alphaMul, 0, 1);
        ctx.beginPath();
        for (var hi = 0; hi < hull.edges.length; hi++) {
          var he2 = hull.edges[hi], ha2 = P[he2[0]], hb2 = P[he2[1]];
          if (!ha2 || !hb2) continue;
          ctx.moveTo(ha2.x, ha2.y); ctx.lineTo(hb2.x, hb2.y);
        }
        ctx.stroke();
      };

      var lw = Math.max(0.7, (0.7 + mat * 1.5 + ref * 0.5 + heat * 0.5) * dpr);
      var col = heat > 0.6 ? th.gold : th.cyan;

      if (amp <= 0.002 || !bb2) {
        strokeHull(lw, base + 0.12 * mat * reveal, col);
      } else {
        // the crest slides along the diagonal; two rates in a golden ratio beat
        var tt2 = nowT / 1000, ph2 = (L.shimmer || 0);
        var cpos = ((tt2 * 0.34 + ph2 * 0.16) % 1 + 1) % 1;
        var g2 = ctx.createLinearGradient(bb2.x0, bb2.y0, bb2.x1, bb2.y1);
        var STOPS = 9;
        for (var gi = 0; gi < STOPS; gi++) {
          var u3 = gi / (STOPS - 1);
          // shortest distance round the loop, so the crest wraps without popping
          var dd = Math.abs(u3 - cpos); if (dd > 0.5) dd = 1 - dd;
          var core = Math.exp(-(dd * dd) / 0.012);          // tight bright core
          var halo = Math.exp(-(dd * dd) / 0.075);          // the light around it
          var aa = clamp(base + amp * (core * 0.75 + halo * 0.45), 0, 1);
          g2.addColorStop(u3, 'rgba(' + rgbOf(core > 0.35 ? th.cyan : col) + ',' + aa.toFixed(3) + ')');
        }
        // bloom first, wide and dim; then the core, tight and bright
        strokeHull(lw * 3.2, (base + amp * 0.30) * 0.34, g2);
        strokeHull(lw, 1, g2);
      }
    }

    // Vertices — one path, filled once (an arc call per point is ~950 a frame
    // across the mark). Only worth drawing once the letter is actually charged.
    // As the letter completes, the INTERIOR nodes retire and only the hull's own
    // vertices are kept: a finished form shows its corners, not its construction.
    if (heat > 0.38 || mat > 0.25) {
      ctx.fillStyle = th.ink;
      ctx.globalAlpha = clamp((0.25 + heat * 0.7) * (1 - mat * 0.55) * reveal, 0, 1);
      var vr = (0.7 + heat * 1.3) * dpr;
      ctx.beginPath();
      for (i = 0; i < P.length; i++) {
        var p = P[i];
        if (mat > 0.5 && !hull.vertex[i]) continue;      // interior nodes retire
        var r = vr * p.p * 1.4;
        ctx.moveTo(p.x + r, p.y); ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
      }
      ctx.fill();
      if (mat > 0.5) {                                    // the corners, precisely
        ctx.fillStyle = th.cyan;
        ctx.globalAlpha = clamp((mat - 0.5) * 1.4 * reveal, 0, 1);
        ctx.beginPath();
        for (i = 0; i < P.length; i++) {
          if (!hull.vertex[i]) continue;
          var q = P[i], rr = 0.9 * dpr * q.p;
          ctx.moveTo(q.x + rr, q.y); ctx.arc(q.x, q.y, rr, 0, Math.PI * 2);
        }
        ctx.fill();
      }
    }
    // the snap flash when a letter triangulates or is expressed at
    if (L.flash > 0.02) { ctx.globalAlpha = L.flash * 0.5 * reveal; ctx.strokeStyle = th.ink; ctx.lineWidth = 1.6 * dpr;
      var bb = L.bbox; if (bb) ctx.strokeRect(bb.x0, bb.y0, bb.x1 - bb.x0, bb.y1 - bb.y0); }
    ctx.restore();
  };

  // ── lifecycle ─────────────────────────────────────────────────────────
  // ── maturity persists ───────────────────────────────────────────────────
  // A build that resets every reload is not a build. Maturity is written per
  // letter and restored on the next visit, so the mark keeps what it earned.
  // Wrapped: a browser with storage blocked must still run, just without memory.
  var MAT_KEY = 'dv_mark_maturity_v1';
  Field.prototype._loadMaturity = function () {
    var m = null;
    try { m = JSON.parse(global.localStorage.getItem(MAT_KEY) || 'null'); } catch (e) {}
    if (!m || !m.length) return;
    for (var i = 0; i < this.letters.length && i < m.length; i++) {
      var rec = m[i], v, rv;
      if (rec && rec.length === 2) { v = clamp(+rec[0] || 0, 0, 1); rv = clamp(+rec[1] || 0, 0, 1); }
      else { v = clamp(+rec || 0, 0, 1); rv = 0; }        // v1 saves were a bare number
      var L = this.letters[i];
      L.mat = v; L.ref = rv;
      // maturity is restored in full, but the MESH it is allowed to build is
      // still capped — a visitor returning on a slow phone keeps everything they
      // earned and simply renders it at a depth that device can hold
      L.tier = Math.min(this._tierCap == null ? 1 : this._tierCap,
                        v >= 0.854 ? 3 : v >= 0.618 ? 2 : v >= 0.382 ? 1 : 0);
      for (var t = 1; t <= L.tier; t++) if (!L.tiers[t]) L.tiers[t] = subdivide(L.tiers[t - 1]);
      L.mesh = L.tiers[L.tier];
    }
  };
  Field.prototype._saveMaturity = function () {
    try {
      var out = [];
      for (var i = 0; i < this.letters.length; i++)
        out.push([+(this.letters[i].mat || 0).toFixed(4), +(this.letters[i].ref || 0).toFixed(4)]);
      global.localStorage.setItem(MAT_KEY, JSON.stringify(out));
    } catch (e) {}
  };
  // what the mark has become, for anything that wants to read it
  Field.prototype.maturity = function () {
    var sum = 0, i;
    for (i = 0; i < this.letters.length; i++) sum += this.letters[i].mat || 0;
    var rs = 0; for (i = 0; i < this.letters.length; i++) rs += this.letters[i].ref || 0;
    return { mean: this.letters.length ? sum / this.letters.length : 0,
             refine: this.letters.length ? rs / this.letters.length : 0,
             tiers: this.letters.map(function (L) { return L.tier; }),
             triangles: this.letters.reduce(function (a, L) { return a + L.mesh.tris.length; }, 0) };
  };

  // ── the letter as a menu (the periphery binding) ────────────────────────
  // The nine stations of the periphery frame (engine/ngn/periphery-frame.js) are the letters of the
  // word, counted 0…8 — D E L T A V E R S — with the tenth letter, the closing E, carried by the
  // footer. Opening a menu therefore EXPANDS ITS LETTER: openness is the letter's hover charge, and a
  // menu opened all the way advances that letter one subdivision tier (capped exactly like maturity,
  // so a slow device is never talked into a mesh it cannot hold). Rate-limited: a letter cannot be
  // pumped by waving the pointer at its dock.
  Field.prototype.expand = function (i, amt) {
    var L = this.letters[i]; if (!L) return this;
    var v = clamp(amt == null ? 1 : amt, 0, 1);
    L.charge.hover = Math.max(L.charge.hover || 0, v);
    if (v < 0.9) return this;
    var t = now();
    if (L.expAt && t - L.expAt < 2400) return this;              // one tier per open, not per frame
    var cap = this._tierCap == null ? 1 : this._tierCap;
    if (L.tier >= cap || L.tier >= 3) return this;
    L.tier++;
    if (!L.tiers[L.tier]) L.tiers[L.tier] = subdivide(L.tiers[L.tier - 1]);
    L.mesh = L.tiers[L.tier]; L.flash = 1; L.expAt = t;
    var d = this._read(L, 'menu'); d.tier = L.tier; d.triangles = L.mesh.tris.length;
    this.emit('letter', d);
    return this;
  };

  // ── the event contract ──────────────────────────────────────────────────
  // The mark listens on the document rather than exposing knobs a page has to
  // know about, so any control surface — a menu, a key, another substrate — can
  // drive it without holding a reference to it. Everything is optional: nothing
  // here is required for the mark to run.
  //   dv:pace     { value }  1 = true time; <1 slower, >1 quicker
  //   dv:shimmer  { on }     the slow light along the struts
  //   dv:refine   { on }     continuous refinement past the last tier
  //   dv:replay   {}         run the genesis again
  //   dv:letter   { index, open }  a periphery menu at station `index` is `open` 0..1 — expand that letter
  Field.prototype.setPace = function (v) { this.pace = Math.max(0.2, Math.min(4, +v || 1)); return this; };
  Field.prototype._wireEvents = function () {
    var self = this;
    this._bound.ev = {
      'dv:pace':    function (e) { self.setPace(e.detail && e.detail.value); },
      'dv:shimmer': function (e) { self.shimmerOn = !(e.detail && e.detail.on === false); },
      'dv:refine':  function (e) { self.refineOn = !(e.detail && e.detail.on === false); },
      'dv:replay':  function ()  { try { self.replay && self.replay(); } catch (er) {} },
      'dv:letter':  function (e) { var d = e.detail || {}; if (d.index != null) self.expand(d.index, d.open); }
    };
    for (var k in this._bound.ev) doc.addEventListener(k, this._bound.ev[k]);
  };
  Field.prototype._unwireEvents = function () {
    if (!this._bound.ev) return;
    for (var k in this._bound.ev) doc.removeEventListener(k, this._bound.ev[k]);
    this._bound.ev = null;
  };

  Field.prototype.start = function () {
    var self = this;
    if (!this._built) this._build();
    if (this.pace == null) this.pace = 1;
    if (this.shimmerOn == null) this.shimmerOn = true;
    if (this.refineOn == null) this.refineOn = true;
    this._wireEvents();
    this._loadMaturity();
    this._bound.save = function () { self._saveMaturity(); };
    global.addEventListener('pagehide', this._bound.save);
    this._saveTimer = setInterval(this._bound.save, 8000);
    this._resize();
    this._bound.resize = function () { self._resize(); };
    this._bound.vis = function () { self._hidden = doc.hidden; };
    global.addEventListener('resize', this._bound.resize);
    doc.addEventListener('visibilitychange', this._bound.vis);
    this._wirePointer(); this._wireView();
    this._t0 = now(); this.phaseT = 0;
    if (this.reduceMotion) { this.phase = 8; this._draw(now()); cancelAnimationFrame(this._raf); this._raf = 0;
      // Still interactive: repaint on pointer/senses without an animation loop. Kept on `_bound` so
      // stop() can remove it — as a bare local it survived every stop(), and three restarts under
      // reduced motion left three of them repainting a field that had been swapped out.
      this._bound.repaint = function () { self._last = 0; self._draw(now()); cancelAnimationFrame(self._raf); self._raf = 0; };
      global.addEventListener('pointermove', this._bound.repaint, { passive: true });
      global.addEventListener('mousemove', echoOf(this._bound.repaint), { passive: true });
      return this; }
    this._raf = requestAnimationFrame(function (n) { self._draw(n); });
    return this;
  };

  Field.prototype.stop = function () {
    cancelAnimationFrame(this._raf); this._raf = 0;
    this._unwireEvents();
    this._saveMaturity();
    if (this._saveTimer) { clearInterval(this._saveTimer); this._saveTimer = 0; }
    if (this._bound.save) global.removeEventListener('pagehide', this._bound.save);
    if (this._bound.resize) global.removeEventListener('resize', this._bound.resize);
    // every pointer binding has a mouse echo beside it, so every removal needs its pair — echoOf returns
    // the same wrapper for the same handler, so the removal finds exactly what the addition bound
    if (this._bound.move) {
      global.removeEventListener('pointermove', this._bound.move);
      global.removeEventListener('mousemove', echoOf(this._bound.move));
    }
    if (this._bound.repaint) {
      global.removeEventListener('pointermove', this._bound.repaint);
      global.removeEventListener('mousemove', echoOf(this._bound.repaint));
      this._bound.repaint = null;
    }
    if (this._bound.leave) {
      global.removeEventListener('pointerleave', this._bound.leave);
      global.removeEventListener('mouseleave', echoOf(this._bound.leave));
    }
    if (this._bound.vis) doc.removeEventListener('visibilitychange', this._bound.vis);
    if (this._io) { try { this._io.disconnect(); } catch (e) {} this._io = null; }
    return this;
  };

  var DV = {
    Field: Field,
    delaunay: delaunay,
    subdivide: subdivide,
    buildGlyph: buildGlyph,
    GLYPH: GLYPH,
    version: '1.0.0'
  };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVWordmark = DV;
  if (!global.DVDeltaverse) global.DVDeltaverse = DV;   // a page with no DeltaVerse ground of its own (the Space)
})(typeof window !== 'undefined' ? window : this);
