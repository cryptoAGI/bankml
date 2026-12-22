// SPDX-License-Identifier: MIT OR Apache-2.0
// The landing's "bankML on this device": the install plan for what this browser says the device is. Read here, never
// sent: the same recogniser and plan (uif-space.js) as Ask's not-found card. Without them the page's own text stands.
"use strict";
(async function () {
  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...kids) => { const e = Object.assign(document.createElement(tag), props); e.append(...kids.filter(Boolean)); return e; };
  const NAME = { "linux-x64": "Linux on x86-64", "linux-arm": "Linux on ARM", windows: "Windows", mac: "macOS",
    chromeos: "ChromeOS", phone: "a phone", tablet: "a tablet" };
  const VERDICT = { fast: "bankML runs here with its fast kernels.", slow: "bankML runs here, more slowly for now.",
    no: "bankML does not run on this device yet." };
  const copyButton = (text) => el("button", { type: "button", className: "od-copy", textContent: "copy", onclick: async (e) => {
    const b = e.currentTarget;
    try { await navigator.clipboard.writeText(text); b.textContent = "copied"; } catch { b.textContent = "select and copy"; }
    setTimeout(() => { b.textContent = "copy"; }, 2000);
  } });
  for (const b of document.querySelectorAll("#ondevice [data-copy]")) b.replaceWith(copyButton($(b.dataset.copy).textContent));

  const u = window.BankmlSpaceUIF || {}, box = $("ondevice-plan");
  if (!box || !u.installPlan || !u.recognise) return;
  let platform = "unknown";
  try { platform = u.recognise(await u.readHints()); } catch { /* hints refused */ }
  const plan = u.installPlan(platform, location.origin), no = plan.verdict === "no", code = plan.commands.join("\n");
  box.replaceChildren(
    el("p", { className: "od-device" }, el("b", { textContent: NAME[platform] ? `This device: ${NAME[platform]}. ` : "This device: not reported by the browser. " }), NAME[platform] ? VERDICT[plan.verdict] || "" : ""),
    el("p", { textContent: no ? "On a Linux or Windows computer, open this page there and install it. Here, bankML in this browser answers with the same verification." : plan.lede }),
    ...(code ? [el("div", { className: "od-code" }, el("pre", { textContent: code }), copyButton(code))] : []),
    ...plan.notes.map((n) => el("p", { className: "od-note", textContent: n })));
  $("ondevice").dataset.verdict = plan.verdict;
})();
