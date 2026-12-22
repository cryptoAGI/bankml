#!/usr/bin/env node
// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * serve-space.mjs: serves the Space's page (hf/space) on this machine, with GET /__diag (tools/diag.mjs), so that
 * browseML's answers are measured as bankml serve's are: the engine's threads' CPU time, the page's memory and the
 * processor's joules (meter.js). Zero dependencies.
 *
 *   node tools/serve-space.mjs [port] [folder]    default 7875, hf/space; 127.0.0.1 only
 *   → http://127.0.0.1:7875/
 *
 * The same page on Hugging Face has no /__diag: there meter.js says "not measured" and the dashboard says why.
 * COOP same-origin and COEP credentialless are sent, as the Space sends them (hf/README.md), so browseML runs on threads.
 */
import { createServer } from 'http';
import { createReadStream, statSync } from 'fs';
import { join, resolve, extname, normalize, sep, dirname } from 'path';
import { fileURLToPath } from 'url';
import { serveDiag } from './diag.mjs';   // pure Node.js: fs and http only

const HERE = dirname(fileURLToPath(import.meta.url));
const PORT = parseInt(process.argv[2] || '7875', 10);
const ROOT = resolve(process.argv[3] || join(HERE, '..', 'hf', 'space'));
const TYPES = { '.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.mjs': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8', '.css': 'text/css; charset=utf-8', '.svg': 'image/svg+xml', '.png': 'image/png',
  '.wasm': 'application/wasm', '.md': 'text/markdown; charset=utf-8', '.txt': 'text/plain; charset=utf-8', '.ico': 'image/x-icon' };

createServer((req, res) => {
  let p;
  try { p = decodeURIComponent((req.url || '/').split('?')[0]); } catch { res.writeHead(400).end('bad request'); return; }
  if (p === '/__diag') { serveDiag(req, res); return; }
  if (/(^|\/)\./.test(p)) { res.writeHead(404).end('not found'); return; }
  if (p.endsWith('/')) p += 'index.html';
  const file = join(ROOT, normalize(p).replace(/^(\.\.[/\\])+/, ''));
  if (file !== ROOT && !file.startsWith(ROOT + sep)) { res.writeHead(403).end('forbidden'); return; }
  let st;
  try { st = statSync(file); } catch { res.writeHead(404).end('not found: ' + p); return; }
  if (st.isDirectory()) { res.writeHead(302, { Location: p + '/' }).end(); return; }
  res.writeHead(200, { 'Content-Type': TYPES[extname(file).toLowerCase()] || 'application/octet-stream', 'Content-Length': st.size, 'Cache-Control': 'no-store',
    'Cross-Origin-Opener-Policy': 'same-origin', 'Cross-Origin-Embedder-Policy': 'credentialless' });
  createReadStream(file).pipe(res);
}).listen(PORT, '127.0.0.1', () => console.log('[serve-space] ' + ROOT + ' → http://127.0.0.1:' + PORT + '/  (with /__diag, this machine only)'));
