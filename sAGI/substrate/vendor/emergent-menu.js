/*!
 * DeltaVerse nGn — emergent menu (DVEmergentMenu: a menu that arrives before you ask).
 *
 * A menu docked to any of the eight positions on a screen — four edges and four corners — that does
 * not wait to be clicked. Its openness tracks the pointer's DISTANCE to its dock, so it unfolds as you
 * approach and folds as you leave: the anticipation is the interaction, and by the time the pointer
 * arrives the choice is already made available. Hovering an item WARMS it (an onWarm hook builds
 * whatever the item will need, paused) so selection costs no first frame.
 *
 * It is also furniture, and furniture moves:
 *   · drag the handle              → the menu re-docks to whichever of the eight positions is nearest,
 *                                    previewing the destination as you go
 *   · press and hold an item (380ms) → the item lifts out of the list and can be dragged to reorder
 *   · drag the resize grip        → the menu scales, and the emergence radius scales with it, so a
 *                                    larger menu reaches further — size and reach stay proportional
 * Dock, order and scale persist per menu id.
 *
 * Light  : the dock's own corner glows as the menu opens; a lifted item casts and the gap it left holds.
 * Action : pointer distance → openness · drag → dock · hold+drag → order · grip → scale.
 *
 * Prototype lane (.js, zero-dep, UMD). Honors prefers-reduced-motion (opens on hover/focus, no easing).
 *   var m = DVEmergentMenu.mount({ id:'layers', anchor:'bottom-left', label:'⟁ layers',
 *                                  items:[{id,label}], onSelect:fn, onWarm:fn });
 *   m.select(id); m.setAnchor('top-right'); m.destroy();
 *
 * Three hooks let a host frame own the menu without the menu knowing the frame (used by
 * DVPeripheryMenus to stand the eight docks in the periphery's x·y·z):
 *   className : extra class on the host element
 *   onOpen(v) : openness 0..1 as it changes — the host can spend it elsewhere (a dock's charge, a letter)
 *   place(host, anchor, scale) : return true to take over placement entirely (default docking is skipped)
 */
(function (global) {
  'use strict';
  var doc = global.document;
  var ANCHORS = ['top-left','top','top-right','right','bottom-right','bottom','bottom-left','left'];
  var PHI = 1.6180339887;

  function el(tag, cls, txt) { var e = doc.createElement(tag); if (cls) e.className = cls; if (txt != null) e.textContent = txt; return e; }
  function clamp(v, a, b) { return v < a ? a : v > b ? b : v; }

  // where a dock sits, as a fraction of the viewport
  function anchorPoint(a, W, H) {
    var x = a.indexOf('left') >= 0 ? 0 : a.indexOf('right') >= 0 ? W : W/2;
    var y = a.indexOf('top')  >= 0 ? 0 : a.indexOf('bottom') >= 0 ? H : H/2;
    return { x: x, y: y };
  }
  function nearestAnchor(x, y, W, H) {
    var best = ANCHORS[0], bd = Infinity;
    for (var i = 0; i < ANCHORS.length; i++) {
      var p = anchorPoint(ANCHORS[i], W, H), d = Math.hypot(p.x - x, p.y - y);
      if (d < bd) { bd = d; best = ANCHORS[i]; }
    }
    return best;
  }

  var CSS_ID = 'dv-emergent-menu-css';
  function ensureCss() {
    if (doc.getElementById(CSS_ID)) return;
    var st = el('style'); st.id = CSS_ID;
    st.textContent = [
      '.dv-em{position:fixed;z-index:8;--open:0;--scale:1;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;',
      'font-size:calc(10.5px*var(--scale));letter-spacing:.14em;text-transform:uppercase;user-select:none;touch-action:none}',
      '.dv-em .dv-em-h{color:rgba(var(--cy,34,211,238),calc(.34 + .5*var(--open)));cursor:grab;padding:4px 2px;white-space:nowrap;transition:color .3s ease}',
      '.dv-em.dragging .dv-em-h{cursor:grabbing}',
      '.dv-em ul{list-style:none;margin:0;padding:0;overflow:hidden;',
      'max-height:calc(var(--open)*var(--h,150px));opacity:var(--open);transition:max-height .42s cubic-bezier(.2,.7,.2,1),opacity .42s ease}',
      '.dv-em li{padding:calc(3px*var(--scale)) 2px;color:rgba(255,255,255,.38);cursor:pointer;white-space:nowrap;',
      'transform:translateX(calc((1 - var(--open)) * -6px));transition:color .25s ease,transform .42s cubic-bezier(.2,.7,.2,1),opacity .2s}',
      '.dv-em li:hover{color:#fff}',
      '.dv-em li[aria-current="true"]{color:rgba(var(--cy,34,211,238),.92)}',
      '.dv-em li[aria-current="true"]::before{content:"\\2022 "}',
      '.dv-em li.lifted{color:#fff;opacity:.9;transform:translateX(6px) scale(1.04);text-shadow:0 0 12px rgba(var(--cy,34,211,238),.6)}',
      '.dv-em li.gap{opacity:.25}',
      '.dv-em .dv-em-grip{width:calc(9px*var(--scale));height:calc(9px*var(--scale));margin-top:3px;cursor:nwse-resize;',
      'opacity:calc(.25 + .45*var(--open));background:linear-gradient(135deg,transparent 45%,rgba(var(--cy,34,211,238),.9) 45%,rgba(var(--cy,34,211,238),.9) 55%,transparent 55%)}',
      '.dv-em-ghost{position:fixed;z-index:9;pointer-events:none;width:16px;height:16px;border:1px solid rgba(var(--cy,34,211,238),.8);opacity:.7}',
      '@media (prefers-reduced-motion: reduce){.dv-em ul,.dv-em li{transition:none}}'
    ].join('');
    doc.head.appendChild(st);
  }

  function mount(opts) {
    opts = opts || {};
    ensureCss();
    var id = opts.id || 'menu';
    var KEY = 'dv_em_' + id;
    var saved = {};
    try { saved = JSON.parse(global.localStorage.getItem(KEY) || '{}') || {}; } catch (e) {}

    var anchor = saved.anchor || opts.anchor || 'bottom-left';
    var scale  = clamp(+saved.scale || opts.scale || 1, 0.7, 2.2);
    var items  = (opts.items || []).slice();
    if (saved.order && saved.order.length) {           // restore the visitor's own ordering
      var by = {}; items.forEach(function (it) { by[it.id] = it; });
      var re = []; saved.order.forEach(function (k) { if (by[k]) { re.push(by[k]); delete by[k]; } });
      Object.keys(by).forEach(function (k) { re.push(by[k]); });
      items = re;
    }
    var reduce = false;
    try { reduce = matchMedia('(prefers-reduced-motion: reduce)').matches; } catch (e) {}

    var host = el('div', 'dv-em' + (opts.className ? ' ' + opts.className : '')); host.dataset.menu = id;
    var handle = el('div', 'dv-em-h', opts.label || 'menu');
    handle.tabIndex = 0;
    var list = el('ul'); list.setAttribute('role', 'listbox');
    var grip = el('div', 'dv-em-grip'); grip.title = 'resize';
    host.appendChild(handle); host.appendChild(list); host.appendChild(grip);
    (opts.host || doc.body).appendChild(host);

    var current = opts.selected || (items[0] && items[0].id);
    var warmed = {};

    function persist() {
      try { global.localStorage.setItem(KEY, JSON.stringify({
        anchor: anchor, scale: scale, order: items.map(function (i) { return i.id; })
      })); } catch (e) {}
    }

    function place() {
      host.style.setProperty('--scale', scale);
      host.style.setProperty('--h', (items.length * 20 + 12) * scale + 'px');
      if (opts.place) { try { if (opts.place(host, anchor, scale)) return; } catch (e) {} }
      var pad = 13;                                    // F7
      host.style.left = host.style.right = host.style.top = host.style.bottom = 'auto';
      host.style.transform = '';
      if (anchor.indexOf('left') >= 0) host.style.left = pad + 'px';
      else if (anchor.indexOf('right') >= 0) host.style.right = pad + 'px';
      else { host.style.left = '50%'; host.style.transform = 'translateX(-50%)'; }
      if (anchor.indexOf('top') >= 0) host.style.top = pad + 'px';
      else if (anchor.indexOf('bottom') >= 0) host.style.bottom = pad + 'px';
      else { host.style.top = '50%'; host.style.transform = (host.style.transform || '') + ' translateY(-50%)'; }
      host.style.setProperty('--scale', scale);
      host.style.setProperty('--h', (items.length * 20 + 12) * scale + 'px');
    }

    function render() {
      list.innerHTML = '';
      items.forEach(function (it) {
        var li = el('li', null, it.label); li.dataset.id = it.id; li.setAttribute('role', 'option');
        li.setAttribute('aria-current', it.id === current ? 'true' : 'false');
        li.addEventListener('pointerenter', function () { warm(it); });
        li.addEventListener('click', function (e) { if (!li._moved) select(it.id); });
        holdToDrag(li, it);
        list.appendChild(li);
      });
      place();
    }

    function warm(it) {
      if (warmed[it.id] || !opts.onWarm) return;
      try { warmed[it.id] = opts.onWarm(it) || true; } catch (e) {}
    }
    function select(idv) {
      current = idv;
      [].forEach.call(list.children, function (li) { li.setAttribute('aria-current', li.dataset.id === idv ? 'true' : 'false'); });
      var it = items.filter(function (x) { return x.id === idv; })[0];
      if (it) { warm(it); if (opts.onSelect) { try { opts.onSelect(it, warmed[it.id]); } catch (e) {} } }
      persist();
    }

    // ── emergence: openness from pointer distance to the dock ──────────────
    var openTarget = 0, open = 0, raf = 0;
    function reach() { return 190 * Math.pow(scale, 1 / PHI); }   // a bigger menu reaches further
    function onMove(e) {
      if (dragging || lifting) return;
      var r = host.getBoundingClientRect();
      var dx = Math.max(r.left - e.clientX, 0, e.clientX - r.right);
      var dy = Math.max(r.top - e.clientY, 0, e.clientY - r.bottom);
      openTarget = clamp(1 - Math.hypot(dx, dy) / reach(), 0, 1);
      if (reduce) { open = openTarget > 0.02 ? 1 : 0; host.style.setProperty('--open', open); report(); return; }
      if (!raf) raf = requestAnimationFrame(tick);
    }
    function tick() {
      open += (openTarget - open) * 0.18;
      host.style.setProperty('--open', open.toFixed(3));
      report();
      raf = Math.abs(openTarget - open) > 0.002 ? requestAnimationFrame(tick) : 0;
    }
    var lastReport = -1;
    function report() {
      if (!opts.onOpen) return;
      if (Math.abs(open - lastReport) < 0.004) return;     // the host hears changes, not frames
      lastReport = open;
      try { opts.onOpen(open, anchor); } catch (e) {}
    }
    global.addEventListener('pointermove', onMove, { passive: true });
    handle.addEventListener('focus', function () { openTarget = 1; if (!raf) raf = requestAnimationFrame(tick); });

    // ── drag the handle → re-dock to the nearest of the eight ──────────────
    var dragging = false, ghost = null;
    handle.addEventListener('pointerdown', function (e) {
      dragging = true; host.classList.add('dragging');
      handle.setPointerCapture && handle.setPointerCapture(e.pointerId);
      ghost = el('div', 'dv-em-ghost'); doc.body.appendChild(ghost);
      e.preventDefault();
    });
    handle.addEventListener('pointermove', function (e) {
      if (!dragging) return;
      var W = innerWidth, H = innerHeight;
      var a = nearestAnchor(e.clientX, e.clientY, W, H), p = anchorPoint(a, W, H);
      if (ghost) { ghost.style.left = clamp(p.x, 8, W - 24) + 'px'; ghost.style.top = clamp(p.y, 8, H - 24) + 'px'; }
      if (a !== anchor) { anchor = a; place(); }        // live preview: it docks as you go
    });
    function endDrag() {
      if (!dragging) return;
      dragging = false; host.classList.remove('dragging');
      if (ghost && ghost.parentNode) ghost.parentNode.removeChild(ghost);
      ghost = null; persist();
    }
    handle.addEventListener('pointerup', endDrag);
    handle.addEventListener('pointercancel', endDrag);

    // ── press and hold an item → lift → drag to reorder ────────────────────
    var lifting = null, holdT = 0;
    function holdToDrag(li, it) {
      li.addEventListener('pointerdown', function (e) {
        li._moved = false;
        holdT = setTimeout(function () {
          lifting = { li: li, it: it };
          li.classList.add('lifted');
          li.setPointerCapture && li.setPointerCapture(e.pointerId);
        }, 380);                                       // the hold that means "I mean to move this"
      });
      li.addEventListener('pointermove', function (e) {
        if (!lifting || lifting.li !== li) return;
        li._moved = true;
        var sibs = [].slice.call(list.children);
        for (var i = 0; i < sibs.length; i++) {
          if (sibs[i] === li) continue;
          var r = sibs[i].getBoundingClientRect();
          if (e.clientY > r.top && e.clientY < r.bottom) {
            var from = items.indexOf(it), to = sibs.indexOf(sibs[i]);
            items.splice(to, 0, items.splice(from, 1)[0]);
            list.insertBefore(li, to > from ? sibs[i].nextSibling : sibs[i]);
            break;
          }
        }
      });
      function drop() {
        clearTimeout(holdT);
        if (lifting && lifting.li === li) { li.classList.remove('lifted'); lifting = null; persist(); }
        setTimeout(function () { li._moved = false; }, 0);
      }
      li.addEventListener('pointerup', drop);
      li.addEventListener('pointercancel', drop);
      li.addEventListener('pointerleave', function () { clearTimeout(holdT); });
    }

    // ── the grip → scale, and reach scales with it ────────────────────────
    var sizing = false, s0 = 0, y0 = 0;
    grip.addEventListener('pointerdown', function (e) {
      sizing = true; s0 = scale; y0 = e.clientY;
      grip.setPointerCapture && grip.setPointerCapture(e.pointerId); e.preventDefault();
    });
    grip.addEventListener('pointermove', function (e) {
      if (!sizing) return;
      var dy = (anchor.indexOf('bottom') >= 0 ? (y0 - e.clientY) : (e.clientY - y0));
      scale = clamp(s0 + dy / 120, 0.7, 2.2);
      place();
    });
    function endSize() { if (!sizing) return; sizing = false; persist(); }
    grip.addEventListener('pointerup', endSize);
    grip.addEventListener('pointercancel', endSize);

    global.addEventListener('resize', place);

    render(); if (current) select(current);

    return {
      el: host,
      select: select,
      setAnchor: function (a) { if (ANCHORS.indexOf(a) >= 0) { anchor = a; place(); persist(); } return this; },
      anchor: function () { return anchor; },
      open: function () { return open; },
      items: function () { return items.slice(); },
      order: function () { return items.map(function (i) { return i.id; }); },
      scale: function (v) { if (v != null) { scale = clamp(v, 0.7, 2.2); place(); persist(); } return scale; },
      destroy: function () {
        global.removeEventListener('pointermove', onMove);
        global.removeEventListener('resize', place);
        if (host.parentNode) host.parentNode.removeChild(host);
      }
    };
  }

  var DV = { mount: mount, ANCHORS: ANCHORS, version: '1.0.0' };
  if (typeof module !== 'undefined' && module.exports) module.exports = DV;
  global.DVEmergentMenu = DV;
})(typeof window !== 'undefined' ? window : this);
