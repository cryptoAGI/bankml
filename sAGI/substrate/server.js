#!/usr/bin/env node
// SPDX-License-Identifier: MIT OR Apache-2.0
// Preview bankML.substrate without an engine: the console's own page, files and CSP on loopback, with a SIMULATED
// engine behind /api/state and /api/ask (every simulated answer says so). For looking at the drawing, never for numbers.
//   node sAGI/substrate/server.js [port]      then http://127.0.0.1:7876/
//   ask anything containing "tamper" and the receipt names another hash: the seal must go red and stay open
'use strict';
const http = require('http'), fs = require('fs'), path = require('path'), crypto = require('crypto'), { execFileSync } = require('child_process');
const SAGI = path.resolve(__dirname, '..'), CON = path.join(SAGI, 'console'), PORT = Number(process.argv[2] || 7876);
const sha = (t) => crypto.createHash('sha256').update(t).digest('hex');
const PIN = sha('a simulated model');
const build = (what) => execFileSync('python3', ['-B', '-c', `import sys; sys.path.insert(0, sys.argv[1]); import substrate; sys.stdout.write(substrate.${what}())`, SAGI], { encoding: 'utf8', maxBuffer: 1 << 24 });
const STATIC = { '/': 'index.html', '/app.js': 'app.js', '/style.css': 'style.css', '/theme.css': 'theme.css', '/theme.js': 'theme.js', '/thesis.css': 'thesis.css', '/desk.js': 'desk.js',
  '/inspect.js': 'inspect.js', '/uif.js': 'uif/uif.js', '/uif.css': 'uif/uif.css', '/vendor/d3.v7.min.js': 'vendor/d3.v7.min.js', '/engine.js': '../../bankML/status.js', '/engine.css': '../../bankML/status.css' };
const TYPE = { '.js': 'text/javascript', '.css': 'text/css', '.html': 'text/html' };
let busy = false;

function send(res, code, body, type) {
  res.writeHead(code, { 'Content-Type': type + '; charset=utf-8', 'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff',
    'Content-Security-Policy': "default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:" });
  res.end(body);
}
const json = (res, o, code = 200) => send(res, code, JSON.stringify(o), 'application/json');
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

async function ask(req, res) {
  let raw = ''; for await (const c of req) { raw += c; if (raw.length > 1 << 20) return json(res, { error: 'too long' }, 400); }
  let q; try { q = String(JSON.parse(raw).message || ''); } catch (e) { return json(res, { error: 'not JSON' }, 400); }
  res.writeHead(200, { 'Content-Type': 'application/x-ndjson', 'Cache-Control': 'no-store' });
  let gone = false, text = ''; res.on('close', () => { gone = true; }); busy = true;
  await wait(2500);                                                     // the prompt being read
  for (const w of 'This answer is simulated by server.js; no model computed it. It exists so that the lattice, the ticks and the seal can be looked at.'.split(/(?= )/)) {
    if (gone) break; text += w; res.write(JSON.stringify({ piece: w }) + '\n'); await wait(140 + Math.random() * 160);
  }
  busy = false; if (gone) return;
  const answer = /tamper/i.test(q) ? sha(text + '!') : sha(text);
  res.end(JSON.stringify({ done: true, error: null, receipt: { model_sha256: PIN, request_sha256: sha(raw), response_sha256: answer, prompt_tokens: 0, completion_tokens: 0 }, metrics: null }) + '\n');
}

http.createServer((req, res) => {
  const p = req.url.split('?')[0];
  if (!/^(127\.0\.0\.1|localhost)(:\d+)?$/.test(req.headers.host || '')) return send(res, 403, 'loopback only', 'text/plain');
  if (req.method === 'POST') return p === '/api/ask' ? void ask(req, res).catch(() => res.destroy()) : json(res, { error: 'a preview: nothing is changed' }, 400);
  if (STATIC[p]) return fs.readFile(path.join(CON, STATIC[p]), (e, b) => e ? send(res, 404, 'not built', 'text/plain') : send(res, 200, b, TYPE[path.extname(STATIC[p])]));
  try {
    if (p === '/substrate.js') return send(res, 200, build('console_js'), 'text/javascript');
    if (p === '/substrate.css') return send(res, 200, build('console_css'), 'text/css');
  } catch (e) { return send(res, 500, 'python3 could not build it: ' + e.message, 'text/plain'); }
  if (p === '/api/state') return json(res, { serve: { simulated: true, verified: { model_sha256: PIN, verdict: 'play' } }, usage: null, metrics: null, resources: {}, job: { busy: false },
    persona: { name: 'bankML', mantra: 'simulated engine — sAGI/substrate/server.js' }, self: { model: 'simulated', model_sha256: PIN, cpu_percent: busy ? 88 : 4 }, public: false, savante: { url: 'http://127.0.0.1:7873/', up: false } });
  send(res, 404, 'not in the preview', 'text/plain');
}).listen(PORT, '127.0.0.1', () => console.log(`bankML.substrate preview (simulated engine): http://127.0.0.1:${PORT}/`));
