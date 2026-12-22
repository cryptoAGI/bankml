// SPDX-License-Identifier: MIT OR Apache-2.0
// RAGE search over bankML's FAQ, in the page: no model, no server, nothing sent anywhere.
// The words, the stop words and BM25 are sAGI/ragesearch.py's (the ragesearch/1 standard), so both rank the same
// passages alike; testing/test_space_rage.mjs compares them. The one source is faq.html itself, read when needed.
//   search(faq, q)    the entries that match, best first: two legs (the whole entry; its question and its other
//                     phrasings, data-ask) fused by rank (RRF, k = 60)
//   answer(faq, q)    the entry that answers q, or null. A score alone is never enough ("a poem about rust" scores high
//                     on the entry about Rust): the question must be the entry's own, or nearly all of its words must
//                     be the entry's question's words, with a clear lead over the next entry
//   passages(faq, q)  the FAQ passages that go to a model with a question
export const RRF_K = 60;
const K1 = 1.2, B = 0.75;
const STOP = new Set(("the and for are was were this that with from what which who whom how why when where does did doing " +
  "done can could would should will shall may might must have has had having been being into onto over " +
  "under about your yours you its they them their there here then than also just only very more most " +
  "some any all not but yes our ours ask tell me my mine please").split(" "));
export const toks = (t) => String(t || "").toLowerCase().match(/[a-z0-9]+/g) || [];
export function queryTerms(q) {
  return [...new Set(toks(q).filter((w) => w.length > 2 && !STOP.has(w)))];
}

/** BM25 over [{ title?, text }]; the title counts twice, as in ragesearch.py. */
export class BM25 {
  constructor(passages) {
    this.p = passages; this.tf = []; this.ln = []; this.df = new Map();
    for (const x of passages) {
      const tf = new Map();
      for (const w of toks(`${x.title || ""} ${x.title || ""} ${x.text || ""}`)) tf.set(w, (tf.get(w) || 0) + 1);
      this.tf.push(tf); this.ln.push([...tf.values()].reduce((a, b) => a + b, 0));
      for (const w of tf.keys()) this.df.set(w, (this.df.get(w) || 0) + 1);
    }
    this.n = passages.length;
    this.avg = this.n ? this.ln.reduce((a, b) => a + b, 0) / this.n : 1;
  }
  idf(w) { const d = this.df.get(w) || 0; return Math.log(1 + (this.n - d + 0.5) / (d + 0.5)); }
  /** [[index, score]], best first */
  scores(q) {
    const words = queryTerms(q), out = [];
    this.tf.forEach((tf, i) => {
      let s = 0;
      for (const w of words) { const f = tf.get(w); if (f) s += this.idf(w) * f * (K1 + 1) / (f + K1 * (1 - B + B * this.ln[i] / this.avg)); }
      if (s > 0) out.push([i, s]);
    });
    return out.sort((a, b) => b[1] - a[1]);
  }
}

// ── faq.html, read as text: its entries are <details id data-ask="phrasing | phrasing"><summary>…</summary>…</details>
const ENTITY = { amp: "&", lt: "<", gt: ">", quot: '"', nbsp: " ", "#39": "'", middot: "·" };
const plain = (h) => h.replace(/<[^>]+>/g, "").replace(/&(#?\w+);/g, (m, e) => ENTITY[e] ?? m).replace(/\s+/g, " ").trim();
/** The readable blocks of an entry, in order; a list item keeps its bullet, a heading leads what follows it. The
 *  "more" lines (links only) are left to the FAQ itself. */
function blocksOf(html) {
  const out = []; let head = "";
  for (const m of html.matchAll(/<(p|li|h3|h4|tr|div class="stat")([^>]*)>([\s\S]*?)<\/(?:p|li|h3|h4|tr|div)>/g)) {
    const [, tag, attrs, body] = m;
    if (/class="more"/.test(attrs)) continue;
    const t = plain(tag === "tr" ? body.replace(/<\/td>\s*<td>/, ": ") : tag.startsWith("div") ? body.replace("</b>", " ") : body);
    if (!t) continue;
    if (tag === "h3" || tag === "h4") { head = t; continue; }
    out.push({ head, text: (tag === "p" ? "" : "• ") + t });
  }
  return out;
}
export function parseFaq(html) {
  const entries = [];
  for (const m of html.matchAll(/<details([^>]*)>\s*<summary>([\s\S]*?)<\/summary>([\s\S]*?)<\/details>/g)) {
    const id = (/\bid="([^"]+)"/.exec(m[1]) || [])[1]; if (!id) continue;
    const asks = plain((/\bdata-ask="([^"]*)"/.exec(m[1]) || [])[1] || "").split("|").map((s) => s.trim()).filter(Boolean);
    entries.push({ id, title: plain(m[2]), asks, blocks: blocksOf(m[3]) });
  }
  const text = (e) => e.blocks.map((b) => `${b.head} ${b.text}`).join(" ");
  const flat = entries.flatMap((e) => e.blocks.map((b) => ({ entry: e, title: `${e.title} ${b.head}`, text: b.text })));
  return { entries,
    whole: new BM25(entries.map((e) => ({ title: e.title, text: text(e) }))),
    heads: new BM25(entries.map((e) => ({ text: [e.title, ...e.asks].join(" ") }))),
    flat: new BM25(flat) };
}
let loading = null;
/** The FAQ, read once a page. A failure is not kept: the next question tries again. */
export function loadFaq(url = "faq.html") {
  loading ||= fetch(url).then((r) => { if (!r.ok) throw new Error(`the FAQ answered HTTP ${r.status}`); return r.text(); })
    .then(parseFaq).catch((e) => { loading = null; throw e; });
  return loading;
}

export function search(faq, q, k = 8) {
  const acc = new Map();
  for (const leg of [faq.whole, faq.heads]) leg.scores(q).forEach(([i], r) => acc.set(i, (acc.get(i) || 0) + 1 / (RRF_K + r + 1)));
  return [...acc].sort((a, b) => b[1] - a[1]).slice(0, k).map(([i]) => faq.entries[i]);
}

const QUOTE = 900;   // characters: what an answer window reads at a glance; the rest is one click away
/** The entry's own words: all of it when short, else its opening and then the blocks that match the question best. */
function quote(e, q) {
  const all = e.blocks, size = (bs) => bs.reduce((a, b) => a + b.text.length, 0);
  let keep = all.map((_, i) => i);
  if (size(all) > QUOTE) {
    const order = [0, ...new BM25(all.map((b) => ({ title: b.head, text: b.text }))).scores(q).map(([i]) => i), ...keep];
    keep = []; let n = 0;
    for (const i of order) { if (keep.includes(i)) continue; if (keep.length && n + all[i].text.length > QUOTE) break; keep.push(i); n += all[i].text.length; }
    keep.sort((a, b) => a - b);
  }
  let last = "";
  const text = keep.map((i) => { const b = all[i], h = b.head && b.head !== last ? b.head + "\n" : ""; last = b.head; return h + b.text; }).join("\n\n");
  return { text, whole: keep.length === all.length };
}

// one word in its plain and plural form counts as the same word when a question is held against an entry's
const stem = (w) => (w.length > 3 && w.endsWith("s") && !w.endsWith("ss") ? w.slice(0, -1) : w);
export function answer(faq, q, { exactOnly = false } = {}) {
  const said = toks(q).join(" "); if (!said) return null;
  const hit = (e, how) => ({ entry: e, how, ...quote(e, q) });
  const own = faq.entries.find((e) => [e.title, ...e.asks].some((t) => toks(t).join(" ") === said));
  if (own) return hit(own, "exact");
  if (exactOnly) return null;
  const words = [...new Set(queryTerms(q).map(stem))]; if (!words.length) return null;
  // how much each word tells the entries apart: a word in every question (bankML) tells nothing, one in none the most
  const heads = faq.entries.map((e) => new Set([e.title, ...e.asks].flatMap(toks).map(stem)));
  const n = heads.length, weight = (w) => { const d = heads.filter((h) => h.has(w)).length; return Math.log(1 + (n - d + 0.5) / (d + 0.5)); };
  const total = words.reduce((a, w) => a + weight(w), 0);
  const cover = heads.map((h, i) => [i, words.reduce((a, w) => a + (h.has(w) ? weight(w) : 0), 0) / total]).sort((a, b) => b[1] - a[1]);
  const [best, second] = cover;
  if (best[1] < 0.8 || (second && best[1] - second[1] < 0.2)) return null;
  return hit(faq.entries[best[0]], "words");
}

/** What a model is given with a question: at most `k` FAQ passages, each whole, that match it well (BM25 ≥ 2.5). */
export function passages(faq, q, k = 2) {
  const top = faq.flat.scores(q).filter(([, s]) => s >= 2.5).slice(0, k).map(([i]) => faq.flat.p[i]);
  if (!top.length) return { text: "", ids: [] };
  return { ids: top.map((p) => p.entry.id), text: "CONTEXT — passages of bankML's FAQ that match this question:\n" + top.map((p) => `- ${p.title.trim()}: ${p.text.replace(/^• /, "")}`).join("\n") };
}
