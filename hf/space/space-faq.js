// SPDX-License-Identifier: MIT OR Apache-2.0
// The FAQ page: its search box (space-rage.js, the same search the Ask page's field uses) and links to one entry.
import { loadFaq, search } from "./space-rage.js";

const $ = (id) => document.getElementById(id);
const entries = [...document.querySelectorAll("#entries details[id]")];
const groups = [...document.querySelectorAll("#entries .faq-group")];

async function find() {
  const q = $("faqsearch").value.trim();
  let best = null;
  if (q) {
    try { best = search(await loadFaq(), q, 6).map((e) => e.id); }
    catch (e) { $("faqcount").textContent = `The search could not read the FAQ (${e.message}). Every entry is below.`; }
    if ($("faqsearch").value.trim() !== q) return;   // typed on while the FAQ was read
  }
  // the matches, best first; every entry again when the box is empty
  for (const d of entries) { const at = best ? best.indexOf(d.id) : 0; d.hidden = at < 0; d.style.order = best ? at : ""; }
  for (const g of groups) g.hidden = !!best;
  if (best) { $("faqcount").textContent = best.length ? `${best.length} ${best.length === 1 ? "entry" : "entries"}, best first` : "No entry has these words."; const d = best.length && $(best[0]); if (d) d.open = true; }
  else if (!q) $("faqcount").textContent = "";
}
$("faqsearch").addEventListener("input", find);
$("faqform").addEventListener("submit", (e) => { e.preventDefault(); find(); });

function show() {
  const d = $(decodeURIComponent(location.hash.slice(1)));
  if (!d || d.tagName !== "DETAILS") return;
  if ($("faqsearch").value) { $("faqsearch").value = ""; find(); }
  d.open = true; d.scrollIntoView({ block: "start" });
}
window.addEventListener("hashchange", show);
show();
