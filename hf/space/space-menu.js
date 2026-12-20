// SPDX-License-Identifier: MIT OR Apache-2.0
// The Space's menu: Models (the landing), Ask (shown once a model is chosen), FAQ and Admin. One panel is open at a
// time; arrow keys move between the entries and the address keeps the open one (#faq, #admin; #logs opens the log
// under Admin). Also this page's own log, which the chat writes to through window.bankmlLog.
// window.bankmlMenu: open(name) · showAsk() — bankml-chat.js calls them when a model is chosen.
"use strict";
(function () {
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
  const ALIAS = { logs: "admin", home: "models" };   // #logs: the log is a part of Admin
  function open(name, focus) {
    const part = ALIAS[name] ? name : null;
    name = ALIAS[name] || name;
    const target = $("tab-" + name);
    if (!target || target.hidden) name = "models";   // Ask before a model is chosen: the models
    for (const t of tabs()) {
      const on = t.id === "tab-" + name;
      t.setAttribute("aria-selected", String(on));
      t.tabIndex = on ? 0 : -1;
      const p = $(t.getAttribute("aria-controls")); if (p) p.hidden = !on;
      if (on) { t.classList.remove("has-news"); if (focus) t.focus(); }
    }
    try { history.replaceState(null, "", "#" + (part || name)); } catch (err) { /* a sandboxed frame */ }
    // the menu stays at the top of the screen: a panel opened from far down a longer one starts under it, not above
    const p = $("panel-" + name), m = $("menu");
    if (p && m && p.getBoundingClientRect().top < m.getBoundingClientRect().bottom - 1) window.scrollTo({ top: window.scrollY + p.getBoundingClientRect().top - m.offsetHeight });
    if (part && $(part)) $(part).scrollIntoView({ block: "start" });
  }
  window.bankmlMenu = {
    open,
    // a model is chosen: Ask joins the menu and opens
    showAsk() { const t = $("tab-ask"); if (t) t.hidden = false; open("ask"); },
  };
  document.addEventListener("click", (e) => {
    const t = e.target.closest('.tabs [role="tab"]'); if (t) { open(t.id.slice(4)); return; }
    const a = e.target.closest('a[href^="#"]'); if (!a) return;
    const name = a.getAttribute("href").slice(1);
    if ($("tab-" + name) || ALIAS[name]) { e.preventDefault(); open(name); return; }
    // a link to an FAQ entry: open the FAQ tab, open the entry, and go to it
    const d = $(name);
    if (d && d.tagName === "DETAILS" && d.closest('[role="tabpanel"]')) {
      e.preventDefault(); open(d.closest('[role="tabpanel"]').id.slice(6)); d.open = true; d.scrollIntoView({ block: "start", behavior: "smooth" });
    }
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
    if (want && ($("tab-" + want) || ALIAS[want])) { if (want !== "ask") open(want); return; }
    // a link to an FAQ entry: its panel, the entry open
    const d = want && $(want);
    if (d && d.tagName === "DETAILS" && d.closest('[role="tabpanel"]')) { open(d.closest('[role="tabpanel"]').id.slice(6)); d.open = true; d.scrollIntoView({ block: "start" }); }
  });
})();
