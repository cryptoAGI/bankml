// SPDX-License-Identifier: MIT OR Apache-2.0
// The page's background: DeltaVerse's triad genesis under everything, and one layer chosen from the ⟁ layers menu
// (kept in this browser). The engine scripts come from deltaverse.pythai.net; the page stands without them.
"use strict";
/* the ground: DeltaVerse's triad genesis, three points and everything after, looping (no letters) */
(() => {
  if (!window.DVTriadGenesis) return;               // the page stands without its ground
  try { window.DVGround = new DVTriadGenesis.Field(document.getElementById('mark'), { loop: true, radius: 0.3 }).start(); } catch (e) {}
})();

/* the bankML substrate: triad genesis under the page, and one layer chosen from the ⟁ layers menu,
   'ground only' first and the default — as on the landing page and in bankML's Savante UI (sAGI/substrate) */
(function layers(){
  if (!window.DVEmergentMenu) return;
  var cv = document.getElementById('layer'), KEY = 'bankml_page';
  var MAKE = {
    'platonic-lattice': function(){ return window.DVPlatonicLattice && new DVPlatonicLattice.Field(cv, { scale:0.30, scope:0.5, pop:9, nested:true }); },
    'prime-horizon':    function(){ return window.DVPrimeHorizon && new DVPrimeHorizon.Field(cv, { cols:110 }); },
    'half-sweep':       function(){ return window.DVHalfSweep && new DVHalfSweep.Field(cv, { axis:'both' }); }
  };
  var layer = 'none';
  try { layer = localStorage.getItem(KEY) || 'none'; } catch (e) {}
  var current = null;
  function mount(id){
    if (current) { try { current.stop(); } catch (e) {} current = null; }
    cv.style.opacity = '0'; layer = id;
    try { localStorage.setItem(KEY, id); } catch (e) {}
    if (!MAKE[id]) return;
    try { current = MAKE[id](); if (current) { current.start(); cv.style.opacity = '0.55'; } } catch (e) {}
    try { document.dispatchEvent(new CustomEvent('dv:layer', { detail: { id: id } })); } catch (e) {}
  }
  DVEmergentMenu.mount({
    id:'bankml-layers', anchor:'bottom-left', label:'⟁ layers', selected:layer,   // explicit: never items[0] by accident
    items:[ {id:'none',label:'ground only'},
            {id:'platonic-lattice',label:'platonic lattice'},
            {id:'prime-horizon',label:'prime horizon'},
            {id:'half-sweep',label:'half sweep'} ],
    onSelect:function(it){ mount(it.id); }
  });
  mount(layer);
})();
