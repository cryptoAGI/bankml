// SPDX-License-Identifier: MIT OR Apache-2.0
// bankML.substrate draws only what happened: the lattice is the pin's bits, the seal is the hash of the text received,
// and watching the page's stream changes nothing in it. No engine, no browser. run: node testing/test_substrate.mjs
import { createRequire } from 'node:module';
import { createHash } from 'node:crypto';
const B = createRequire(import.meta.url)('../sAGI/substrate/bankml_substrate.js');
const sha = (t) => createHash('sha256').update(t).digest('hex');
let fails = 0;
const check = (name, ok) => { fails += !ok; console.log((ok ? 'ok   ' : 'FAIL ') + name); };
const settle = () => new Promise((r) => setTimeout(r, 30));

const pin = sha('weights'), cells = B.bits(pin);
const back = Array.from({ length: 64 }, (_, i) => [0, 1, 2, 3].reduce((v, b) => v * 2 + (cells[i * 4 + b] > 0 ? 1 : 0), 0).toString(16)).join('');
check('the lattice is the pin: its 256 cells read back as the sha256', back === pin);
check('no pin, or one that is not a sha256, is 256 zeros', ['', undefined, 'abc', pin.slice(1), pin.toUpperCase()].every((p) => B.bits(p).every((v) => v === 0)));

/** A page whose fetch answers `lines`, split at awkward byte boundaries; returns what the page read and what was seen. */
async function page(lines, { cut = 7, status = 200, path = '/api/ask' } = {}) {
  const bytes = new TextEncoder().encode(lines), seen = []; let cancelled = null;
  const w = { crypto: globalThis.crypto, ReadableStream, Response };
  w.fetch = async () => new Response(new ReadableStream({
    start(c) { for (let i = 0; i < bytes.length; i += cut) c.enqueue(bytes.slice(i, i + cut)); if (!lines.includes('"open"')) c.close(); },
    cancel(why) { cancelled = why; } }), { status, headers: { 'Content-Type': 'application/x-ndjson' } });
  B.tap(w, (k, d) => seen.push([k, d]));
  return { w, seen, res: await w.fetch(path, { method: 'POST' }), cancelled: () => cancelled };
}
const nd = (...o) => o.map((x) => JSON.stringify(x)).join('\n') + '\n';
const text = 'I am bankML — exact ✓', pieces = [{ piece: 'I am bankML ' }, { piece: '— exact ✓' }];
const good = nd(...pieces, { done: true, error: null, receipt: { response_sha256: sha(text) } });

let p = await page(good), got = await p.res.text(); await settle();
check('the page receives the same bytes, status and headers', got === good && p.res.status === 200 && p.res.headers.get('content-type') === 'application/x-ndjson');
check('a question, its pieces, then the receipt, in that order', p.seen.map((s) => s[0]).join() === 'prompt,tokens,tokens,receipt');
check('a receipt that names the text received closes the seal', p.seen.at(-1)[1].ok === true && p.seen.at(-1)[1].sha === sha(text));
p = await page(nd(...pieces, { done: true, error: null, receipt: { response_sha256: sha(text + '!') } })); await p.res.text(); await settle();
check('a receipt that names another text does not, and the seal shows the hash computed here', p.seen.at(-1)[1].ok === false && p.seen.at(-1)[1].sha === sha(text));
p = await page(nd(pieces[0], { done: true, error: 'the engine stopped', receipt: null })); await p.res.text(); await settle();
check('an answer that failed has no seal', p.seen.at(-1)[0] === 'end' && !p.seen.some((s) => s[0] === 'receipt'));
p = await page(nd(pieces[0])); await p.res.text(); await settle();
check('a stream that breaks off ends, with no seal', p.seen.at(-1)[0] === 'end' && !p.seen.some((s) => s[0] === 'receipt'));
p = await page(nd(pieces[0], { open: 1 })); const rd = p.res.body.getReader(); await rd.read(); await rd.cancel('stop'); await settle();
check("a cancelled answer is cancelled at the engine's side too", p.cancelled() === 'stop' && p.seen.at(-1)[0] === 'end');
p = await page('{"error":"busy"}', { status: 503 }); await settle();
check('a refused question ends, and the page still reads why', p.seen.at(-1)[0] === 'end' && (await p.res.text()) === '{"error":"busy"}');
p = await page(good, { path: '/api/log' }); await p.res.text(); await settle();
check('every other request passes unwatched', p.seen.length === 0);
p = await page(JSON.stringify({ serve: {}, self: { model_sha256: pin, cpu_percent: 41.5 } }), { path: '/api/state' }); await settle();
check('/api/state gives the pin and the measured CPU', p.seen[0][1].pin === pin && p.seen[0][1].cpu === 41.5 && JSON.parse(await p.res.text()).self.cpu_percent === 41.5);
p = await page(JSON.stringify({ serve: null, self: { model_sha256: pin } }), { path: '/api/state' }); await settle();
check('no engine answering: no pin is shown, whatever was last known', p.seen[0][1].pin === '');

console.log(fails ? `${fails} FAILED` : 'all ok');
process.exit(fails ? 1 : 0);
