// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * diag.mjs: this machine's counters for a page's meter (meter.js), the readings bankML's joule meter takes
 * (bankML/sys.rs) plus the browser's worker threads. Zero dependencies; Linux /proc and /sys.
 *
 * ONE FILE, TWO HOMES, kept byte-identical: DeltaVerse scripts/diag.mjs (served by serve-substrate.mjs) and bankml
 * tools/diag.mjs (served by tools/serve-space.mjs). An advance made in one is made in the other.
 *
 * The page is client-side, and so is the machine that runs it: a browser will not tell a page its CPU, memory or
 * power, so the local server that serves the page reads them and answers GET /__diag:
 *   /proc/stat (CPU), /proc/meminfo (memory, swap), the processor's RAPL counters (package and cores), the battery,
 *   and the browser's processes with their DedicatedWorker threads (Chromium names a page's Web Worker threads so).
 * Every value is a cumulative counter or a level: the page takes the differences, so this keeps no state. It answers
 * only this machine (a loopback peer asking with a loopback Host: a DNS-rebinding page gets 403), and it sends process
 * names only, never command lines. Nothing is estimated: a counter that cannot be read is null.
 */
import { readFileSync, readdirSync } from 'fs';
import { execSync } from 'child_process';

const BROWSERS = /^(brave|chrome|chromium|chromium-browse|msedge|opera|vivaldi-bin|firefox|Web Content|Isolated Web Co|WebExtensions)$/;
const LOOPHOST = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;
const LOOPPEER = /^(127\.|::1$|::ffff:127\.)/;
const conf = (k, d) => { try { return Number(execSync('getconf ' + k).toString()) || d; } catch { return d; } };
const CLK = conf('CLK_TCK', 100), PAGE = conf('PAGESIZE', 4096);
const num = (s) => { const n = Number(s); return s !== null && s !== '' && Number.isFinite(n) ? n : null; };
const text = (f) => { try { return readFileSync(f, 'utf8'); } catch { return null; } };
const value = (f) => num((text(f) || '').trim());
const statOf = (t) => { if (!t) return null; const i = t.lastIndexOf(')'); return { comm: t.slice(t.indexOf('(') + 1, i), f: t.slice(i + 2).split(' ') }; };

function battery() {
  try {
    for (const b of readdirSync('/sys/class/power_supply')) {
      if (!/^BAT/.test(b)) continue;
      const p = '/sys/class/power_supply/' + b + '/', status = (text(p + 'status') || '').trim() || null;
      let uw = value(p + 'power_now');
      if (uw === null) { const c = value(p + 'current_now'), v = value(p + 'voltage_now'); uw = c !== null && v !== null ? c * v / 1e6 : null; }
      return { status, watts: status === 'Discharging' && uw ? uw / 1e6 : null };   // on mains it reads the charger, not the computer
    }
  } catch { /* no power_supply class */ }
  return null;
}

function browsers() {
  const out = [];
  let pids = [];
  try { pids = readdirSync('/proc').filter((d) => /^\d+$/.test(d)); } catch { return out; }
  for (const pid of pids) {
    const s = statOf(text('/proc/' + pid + '/stat'));
    if (!s || !BROWSERS.test(s.comm)) continue;
    const p = { pid: +pid, comm: s.comm, ticks: +s.f[11] + +s.f[12], rss: +s.f[21] * PAGE, workers: [] };
    try {
      for (const tid of readdirSync('/proc/' + pid + '/task')) {
        const t = statOf(text('/proc/' + pid + '/task/' + tid + '/stat'));
        if (t && /^DedicatedWorker/.test(t.comm)) p.workers.push({ tid: +tid, ticks: +t.f[11] + +t.f[12] });
      }
    } catch { /* the process ended */ }
    out.push(p);
  }
  return out;
}

/** One reading of every counter. */
export function diag() {
  const stat = text('/proc/stat') || '', cpu = (stat.split('\n')[0] || '').trim().split(/\s+/).slice(1).map(Number);
  const mi = text('/proc/meminfo') || '', kb = (k) => { const m = mi.match(new RegExp('^' + k + ':\\s+(\\d+)', 'm')); return m ? Number(m[1]) * 1024 : null; };
  return {
    at: Date.now(), clk: CLK, cores: (stat.match(/^cpu\d+ /gm) || []).length || null,
    cpu: cpu.length >= 5 ? { total: cpu.reduce((a, b) => a + b, 0), idle: cpu[3] + cpu[4] } : null,   // idle + iowait
    mem: { total: kb('MemTotal'), available: kb('MemAvailable'), swapTotal: kb('SwapTotal'), swapFree: kb('SwapFree') },
    rapl: { package: value('/sys/class/powercap/intel-rapl:0/energy_uj'), cores: value('/sys/class/powercap/intel-rapl:0:0/energy_uj'),
            range: value('/sys/class/powercap/intel-rapl:0/max_energy_range_uj') },
    battery: battery(), procs: browsers()
  };
}

/** Answers GET /__diag on an http server; returns the status it sent. */
export function serveDiag(req, res) {
  if (!LOOPPEER.test(req.socket.remoteAddress || '') || !LOOPHOST.test(req.headers.host || '')) { res.writeHead(403).end('this machine only'); return 403; }
  res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' }).end(JSON.stringify(diag()));
  return 200;
}
