// SPDX-License-Identifier: MIT OR Apache-2.0
// On every page: the links to sibling Spaces, shown once public, and links to other sites, opened in a new tab.
// On the landing: links to the one page this Space used to be (#faq, #faq-…, #admin, #logs) go to the page that has it now.
// On Ask: its two views, Ask and Admin. One is open at a time; arrow keys move between them and the address keeps the
// open one (#admin; #logs opens the log under Admin). And the page's own log, written through window.bankmlLog.
// window.bankmlMenu: open(name), where the page has views.
"use strict";
(function () {
  if (document.body.classList.contains("landing")) {
    const h = location.hash.slice(1);
    const to = /^faq(-|$)/.test(h) ? "faq.html" + (h === "faq" ? "" : "#" + h) : h === "admin" || h === "logs" ? "ask.html#" + h : h === "ask" || h === "models" ? "ask.html" : null;
    if (to) { location.replace(to); return; }
  }
  const $ = (id) => document.getElementById(id);

  // ── the log: what this page did, newest last, kept in this tab only ──────────────────────────────────────────
  const MAX = 300;
  const lines = [];
  window.bankmlLog = (kind, text) => {
    const at = new Date();
    lines.push({ at, kind, text: String(text) });
    if (lines.length > MAX) lines.shift();
    const ol = $("pagelog"); if (!ol) return;
    const empty = ol.querySelector(".empty"); if (empty) empty.remove();
    const li = document.createElement("li");
    li.className = "is-" + kind;
    const t = document.createElement("time"); t.textContent = at.toLocaleTimeString();
    const k = document.createElement("span"); k.className = "k"; k.textContent = kind;
    const x = document.createElement("span"); x.className = "x"; x.textContent = String(text);
    li.append(t, k, x);
    ol.append(li);
    while (ol.children.length > MAX) ol.firstChild.remove();
    const tab = $("tab-admin"); if (tab && kind === "error" && tab.getAttribute("aria-selected") !== "true") tab.classList.add("has-news");
  };
  document.addEventListener("click", async (e) => {
    if (e.target.id === "logclear") { lines.length = 0; const ol = $("pagelog"); ol.textContent = ""; const li = document.createElement("li"); li.className = "empty"; li.textContent = "cleared"; ol.append(li); }
    if (e.target.id === "logcopy") {
      const txt = lines.map((l) => `${l.at.toISOString()} ${l.kind} ${l.text}`).join("\n");
      try { await navigator.clipboard.writeText(txt); e.target.textContent = "copied"; } catch (err) { e.target.textContent = "select and copy"; }
      setTimeout(() => (e.target.textContent = "copy"), 1500);
    }
  });

  // ── the menu ────────────────────────────────────────────────────────────────────────────────────────────────────
  const tabs = () => [...document.querySelectorAll('.tabs [role="tab"]')];
  const ALIAS = { logs: "admin" };   // #logs: the log is a part of Admin
  function open(name, focus) {
    const part = ALIAS[name] ? name : null;
    name = ALIAS[name] || name;
    const target = $("tab-" + name);
    if (!target) return;
    for (const t of tabs()) {
      const on = t.id === "tab-" + name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const p = $(t.getAttribute("aria-controls")); if (p) p.hidden = !on;
      if (on) { t.classList.remove("has-news"); if (focus) t.focus(); }
    }
    try { history.replaceState(null, "", "#" + (part || name)); } catch (err) { /* a sandboxed frame */ }
    // a view opened from far down the other one starts at its top
    const m = $("menu");
    if (m && m.getBoundingClientRect().top < 0) m.scrollIntoView({ block: "start" });
    if (part && $(part)) $(part).scrollIntoView({ block: "start" });
  }
  if (tabs().length) window.bankmlMenu = { open };
  document.addEventListener("click", (e) => {
    const t = e.target.closest('.tabs [role="tab"]'); if (t) { open(t.id.slice(4)); return; }
    const a = e.target.closest('a[href^="#"]'); if (!a) return;
    const name = a.getAttribute("href").slice(1);
    if ($("tab-" + name) || ALIAS[name]) { e.preventDefault(); open(name); return; }
  });
  document.addEventListener("keydown", (e) => {
    const t = e.target.closest && e.target.closest('.tabs [role="tab"]'); if (!t) return;
    const all = tabs().filter((x) => !x.hidden), i = all.indexOf(t);
    const j = e.key === "ArrowRight" ? (i + 1) % all.length : e.key === "ArrowLeft" ? (i - 1 + all.length) % all.length
      : e.key === "Home" ? 0 : e.key === "End" ? all.length - 1 : -1;
    if (j >= 0) { e.preventDefault(); open(all[j].id.slice(4), true); }
  });
  document.addEventListener("DOMContentLoaded", () => {
    const want = location.hash.slice(1);
    if (want && want !== "ask" && ($("tab-" + want) || ALIAS[want])) open(want);
  });

  // the other Spaces: shown, as links, once the Space is public (Hub API); until then not shown at all
  // Hugging Face shows this page in a sandboxed frame: huggingface.co and github.com refuse to be framed
  // (X-Frame-Options: DENY), and the sandbox forbids navigating the whole tab (no allow-top-navigation), but allows
  // new tabs that escape it (allow-popups, allow-popups-to-escape-sandbox). So every link to another site opens in a
  // new tab; links within the page, and links that already choose a target, are left alone.
  const toTop = (a) => {
    if (!a || a.target || !a.href) return;
    try {
      if (new URL(a.href, location.href).origin !== location.origin) { a.target = "_blank"; a.rel = "noopener"; }
    } catch {}
  };
  document.querySelectorAll("a[href]").forEach(toTop);
  document.addEventListener("click", (e) => toTop(e.target.closest?.("a[href]")), true);
  document.querySelectorAll("a[data-space]").forEach(async (a) => {
    try {
      const r = await fetch(`https://huggingface.co/api/spaces/${a.dataset.space}`, { cache: "no-store" });
      if (!r.ok) return;
      a.href = `https://huggingface.co/spaces/${a.dataset.space}`; a.rel = "noopener"; a.hidden = false;
      const item = a.closest("[data-space-item]"); if (item) item.hidden = false;
    } catch { /* offline, or the Hub refused: it stays out of sight */ }
  });
})();
