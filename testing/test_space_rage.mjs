// SPDX-License-Identifier: MIT OR Apache-2.0
// The FAQ search of bankML's Hugging Face pages (hf/space/space-rage.js), on faq.html as it ships: which questions the
// FAQ answers, which go to the model, and the same BM25 ranking as sAGI/ragesearch.py (the ragesearch/1 standard).
// run: node testing/test_space_rage.mjs   (needs python3 for the comparison)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const src = fs.readFileSync(path.join(root, "hf/space/space-rage.js"), "utf8");
const rage = await import("data:text/javascript;base64," + Buffer.from(src).toString("base64"));
const html = fs.readFileSync(path.join(root, "hf/space/faq.html"), "utf8");
const faq = rage.parseFaq(html);
let bad = 0, n = 0;
const check = (ok, what) => { n++; if (!ok) { bad++; console.log("FAIL", what); } };

// every entry is read, whole, with an id of its own
check(faq.entries.length === (html.match(/<details/g) || []).length, "every <details> of faq.html is an entry");
check(new Set(faq.entries.map((e) => e.id)).size === faq.entries.length, "ids are unique");
for (const e of faq.entries) {
  check(e.blocks.length > 0, `${e.id} has text`);
  check(!/[<>]|&\w+;/.test(e.blocks.map((b) => b.text).join(" ").replace(/<(model|id)>/g, "")), `${e.id} is plain text`);
  check(rage.answer(faq, e.title)?.entry === e, `its own question brings ${e.id}`);
  for (const a of e.asks) check(rage.answer(faq, a)?.entry === e, `"${a}" brings ${e.id}`);
}
// what people type → the entry, or null: the model
const ASK = {
  "What is bankML?": "faq-what", "what is a receipt": "faq-verified", "is it private?": "faq-private",
  "does it work on windows": "faq-machine", "how much does it cost": "faq-cost", "do I need a GPU": "faq-machine",
  "why is it slow": "faq-slow", "which models can I run": "faq-models", "how do I install it": "faq-own", "who made this": "faq-thesis",
  "what is savante": "faq-speaker", "can I use it on a mac": "faq-machine", "what is the weather in paris": null,
  "write me a poem about rust": null, "what license": "faq-licence", "why 1-bit": "faq-paragraph",
  // the page's example questions
  "What makes your answers exact, in three sentences?": null, "What is a receipt, and how does this page check it?": "faq-verified",
  "How fast are you on this computer, and what did you measure?": null, "Why 1-bit and ternary models?": "faq-paragraph",
  // not the FAQ's to answer
  "hello": null, "thanks!": null, "what is 2 + 2": null, "write a python web server": null, "translate good morning to french": null,
  "tell me a story about a receipt": null, "what is the capital of france": null, "summarise the history of rust the metal": null,
  "how do I cook rice": null, "write a function that hashes a file": null, "bankml": null, "": null, "???": null,
  "explain quantum computing": null, "what model of car should I buy": null, "is my cat private": null,
};
for (const [q, want] of Object.entries(ASK)) { const got = rage.answer(faq, q)?.entry.id ?? null; check(got === want, `"${q}" → ${got}, expected ${want}`); }
check(rage.answer(faq, "private data", { exactOnly: true }) === null, "in a conversation only an entry's own question is taken");
for (const e of faq.entries) { const a = rage.answer(faq, e.title); check(a.text.length < 1500 && a.text.length > 20, `${e.id}: ${a.text.length} characters shown`); }
// the FAQ page's search finds the entry among its first three
for (const [q, id] of [["license", "faq-licence"], ["memory", "faq-machine"], ["ollama", "faq-uses"], ["nvidia", "faq-release"], ["roadmap", "faq-road"], ["privacy", "faq-private"]])
  check(rage.search(faq, q, 3).some((e) => e.id === id), `search "${q}" finds ${id}: ${rage.search(faq, q, 3).map((e) => e.id)}`);
// a model gets at most two passages, and none for a question the FAQ has nothing on
check(rage.passages(faq, "how does the release gate prove llama.cpp exactness").ids.length > 0, "passages for a question about the gate");
check(rage.passages(faq, "what is the weather in paris").text === "", "no passages about the weather");

// the same ranking and scores as sAGI/ragesearch.py
const docs = faq.entries.map((e) => ({ id: e.id, title: e.title, text: e.blocks.map((b) => `${b.head} ${b.text}`).join(" ") }));
const qs = Object.keys(ASK).filter(Boolean), js = new rage.BM25(docs);
const py = spawnSync("python3", ["-c", `
import json, sys
sys.path.insert(0, ${JSON.stringify(path.join(root, "sAGI"))})
import ragesearch
d = json.load(sys.stdin); ix = ragesearch.BM25(d["docs"])
print(json.dumps([[ragesearch.query_terms(q), ix.scores(q)] for q in d["qs"]]))`], { input: JSON.stringify({ docs, qs }), encoding: "utf8" });
if (py.status !== 0) { console.log("FAIL sAGI/ragesearch.py could not run:", py.stderr); process.exit(1); }
JSON.parse(py.stdout).forEach(([terms, scores], i) => {
  check(JSON.stringify(terms) === JSON.stringify(rage.queryTerms(qs[i])), `query terms of "${qs[i]}"`);
  const mine = js.scores(qs[i]);
  check(mine.length === scores.length && mine.every(([d, s], j) => d === scores[j][0] && Math.abs(s - scores[j][1]) < 1e-9), `BM25 of "${qs[i]}" equals ragesearch.py's`);
});
// what search engines are given (JSON-LD) is what the entries say
const flat = (t) => t.replace(/\s+/g, "").replace(/•/g, "");
for (const q of JSON.parse(/ld\+json">([\s\S]*?)<\/script>/.exec(html)[1]).mainEntity) {
  const e = faq.entries.find((x) => x.title === q.name);
  check(e && flat(e.blocks.map((b) => b.head + b.text).join("")) === flat(q.acceptedAnswer.text), `the structured data of "${q.name}" is its entry`);
}
// the header and the footer are the same on every page (but for the page they mark as open)
const part = (f, tag) => { const t = fs.readFileSync(path.join(root, "hf/space", f), "utf8"); return t.slice(t.indexOf(`<${tag}`), t.indexOf(`</${tag}>`)).replace(/ aria-current="page"/g, ""); };
for (const f of ["ask.html", "faq.html", "huggingbank.html"]) for (const tag of ["header", "footer"]) check(part(f, tag) === part("index.html", tag), `${f}'s ${tag} is index.html's`);

console.log(`space-rage: ${n - bad} of ${n} checks hold · ${faq.entries.length} entries`);
process.exit(bad ? 1 : 0);
