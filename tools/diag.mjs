// SPDX-License-Identifier: MIT OR Apache-2.0
/*
 * diag.mjs: this machine's counters for a page's meter (meter.js), the readings bankML's joule meter takes
 * (bankML/sys.rs) and more. Pure Node.js: the fs module only, no dependencies, no child processes. Linux /proc and /sys.
 *
 * ONE FILE, TWO HOMES, kept byte-identical: DeltaVerse scripts/diag.mjs (served by serve-substrate.mjs) and bankml
 * tools/diag.mjs (served by tools/serve-space.mjs). An advance made in one is made in the other.
 *
 * The page is client-side, and so is the machine that runs it: a browser will not tell a page its CPU, memory or
 * power, so the local server that serves the page reads them and answers GET /__diag:
 *   cpu        /proc/stat: all CPUs' jiffies (total, idle + iowait), and per CPU; /proc/loadavg
 *   freq       each CPU's clock now (cpufreq, kHz → MHz)
 *   pressure   pressure stall information (/proc/pressure/{cpu,memory,io}): avg10 and the stalled µs so far
 *   mem        /proc/meminfo: total, available, swap
 *   rapl       every powercap domain (package, core, uncore, dram, psys …): name, µJ so far, the counter's range
 *   sensors    every hwmon chip: its name, temperatures (°C), power (W), clocks (MHz), fans (rpm), labelled
 *   gpus       each DRM card: busy % (gpu_busy_percent), where the driver gives it
 *   battery    status and watts when discharging
 *   procs      the browser's processes: CPU ticks, RSS, I/O bytes, context switches, threads, and their
 *              DedicatedWorker threads (Chromium names a page's Web Worker threads so) with each one's ticks
 * Counters are cumulative and levels are now: the page takes the differences, so this keeps no state. Ticks are in
 * USER_HZ, which Linux fixes at 100 for /proc (clk). It answers only this machine (a loopback peer asking with a
 * loopback Host: a DNS-rebinding page gets 403) and sends process names only, never command lines. Nothing is
 * estimated: a counter that cannot be read is null or absent.
 */
import { readFileSync, readdirSync } from 'fs';

const BROWSERS = /^(brave|chrome|chromium|chromium-browse|msedge|opera|vivaldi-bin|firefox|Web Content|Isolated Web Co|WebExtensions)$/;
const LOOPHOST = /^(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$/;
const LOOPPEER = /^(127\.|::1$|::ffff:127\.)/;
const CLK = 100;   // USER_HZ: the unit of every tick count in /proc, 100 on every Linux ABI
const num = (s) => { if (s === null || s === undefined || s === '') return null; const n = Number(s); return Number.isFinite(n) ? n : null; };
const text = (f) => { try { return readFileSync(f, 'utf8'); } catch { return null; } };
const value = (f) => { const t = text(f); return t === null ? null : num(t.trim()); };
const list = (d) => { try { return readdirSync(d); } catch { return []; } };
const statOf = (t) => { if (!t) return null; const i = t.lastIndexOf(')'); return { comm: t.slice(t.indexOf('(') + 1, i), f: t.slice(i + 2).split(' ') }; };
const field = (t, k) => { const m = t && t.match(new RegExp('^' + k + ':\\s+(\\d+)', 'm')); return m ? Number(m[1]) : null; };

function cpu() {
  const stat = text('/proc/stat') || '', per = [];
  let all = null;
  for (const line of stat.split('\n')) {
    const m = line.match(/^cpu(\d*)\s+(.*)$/); if (!m) continue;
    const v = m[2].trim().split(/\s+/).map(Number), c = { total: v.reduce((a, b) => a + b, 0), idle: v[3] + (v[4] || 0) };
    if (m[1] === '') all = c; else per.push(c);
  }
  const la = (text('/proc/loadavg') || '').split(' ');
  return { all, per, load: la.length >= 3 ? la.slice(0, 3).map(Number) : null };
}
function freq() {
  return list('/sys/devices/system/cpu').filter((d) => /^cpu\d+$/.test(d)).sort((a, b) => a.slice(3) - b.slice(3))
    .map((d) => { const k = value('/sys/devices/system/cpu/' + d + '/cpufreq/scaling_cur_freq'); return k === null ? null : k / 1000; });
}
function pressure() {
  const o = {};
  for (const k of ['cpu', 'memory', 'io']) {
    const t = text('/proc/pressure/' + k); if (!t) continue;
    const some = t.match(/^some avg10=([\d.]+).*total=(\d+)/m), full = t.match(/^full avg10=([\d.]+).*total=(\d+)/m);
    o[k] = { some10: some ? +some[1] : null, someUs: some ? +some[2] : null, full10: full ? +full[1] : null, fullUs: full ? +full[2] : null };
  }
  return o;
}
function rapl() {
  const out = [];
  for (const d of list('/sys/class/powercap')) {
    if (!/^intel-rapl:\d+(:\d+)?$/.test(d)) continue;   // the AMD and Intel CPUs' RAPL both appear as intel-rapl
    const p = '/sys/class/powercap/' + d + '/';
    out.push({ id: d, name: (text(p + 'name') || d).trim(), uj: value(p + 'energy_uj'), range: value(p + 'max_energy_range_uj') });
  }
  return out;
}
function sensors() {
  const out = [];
  for (const h of list('/sys/class/hwmon')) {
    const p = '/sys/class/hwmon/' + h + '/', files = list(p), chip = { name: (text(p + 'name') || h).trim(), temp: [], power: [], freq: [], fan: [] };
    const label = (k) => { const l = text(p + k + '_label'); return l ? l.trim() : k; };
    for (const f of files) {
      let m;
      if ((m = f.match(/^(temp\d+)_input$/))) { const v = value(p + f); if (v !== null) chip.temp.push({ label: label(m[1]), c: v / 1000 }); }
      else if ((m = f.match(/^(power\d+)_(average|input)$/))) { const v = value(p + f); if (v !== null) chip.power.push({ label: label(m[1]), w: v / 1e6 }); }
      else if ((m = f.match(/^(freq\d+)_input$/))) { const v = value(p + f); if (v !== null) chip.freq.push({ label: label(m[1]), mhz: v / 1e6 }); }
      else if ((m = f.match(/^(fan\d+)_input$/))) { const v = value(p + f); if (v !== null) chip.fan.push({ label: label(m[1]), rpm: v }); }
    }
    if (chip.temp.length || chip.power.length || chip.freq.length || chip.fan.length) out.push(chip);
  }
  return out;
}
function gpus() {
  return list('/sys/class/drm').filter((d) => /^card\d+$/.test(d))
    .map((d) => ({ card: d, busy: value('/sys/class/drm/' + d + '/device/gpu_busy_percent') })).filter((g) => g.busy !== null);
}
function battery() {
  for (const b of list('/sys/class/power_supply')) {
    if (!/^BAT/.test(b)) continue;
    const p = '/sys/class/power_supply/' + b + '/', status = (text(p + 'status') || '').trim() || null;
    let uw = value(p + 'power_now');
    if (uw === null) { const c = value(p + 'current_now'), v = value(p + 'voltage_now'); uw = c !== null && v !== null ? c * v / 1e6 : null; }
    return { status, capacity: value(p + 'capacity'), watts: status === 'Discharging' && uw ? uw / 1e6 : null };   // on mains it reads the charger, not the computer
  }
  return null;
}
function browsers() {
  const out = [];
  for (const pid of list('/proc')) {
    if (!/^\d+$/.test(pid)) continue;
    const s = statOf(text('/proc/' + pid + '/stat'));
    if (!s || !BROWSERS.test(s.comm)) continue;
    const st = text('/proc/' + pid + '/status'), io = text('/proc/' + pid + '/io');
    const p = { pid: +pid, comm: s.comm, ticks: +s.f[11] + +s.f[12], rss: (field(st, 'VmRSS') || 0) * 1024, threads: field(st, 'Threads'),
      ctx: (field(st, 'voluntary_ctxt_switches') || 0) + (field(st, 'nonvoluntary_ctxt_switches') || 0),
      read: io ? field(io, 'read_bytes') : null, write: io ? field(io, 'write_bytes') : null, workers: [] };
    for (const tid of list('/proc/' + pid + '/task')) {
      const t = statOf(text('/proc/' + pid + '/task/' + tid + '/stat'));
      if (t && /^DedicatedWorker/.test(t.comm)) p.workers.push({ tid: +tid, ticks: +t.f[11] + +t.f[12], cpu: +t.f[36] });
    }
    out.push(p);
  }
  return out;
}

/** One reading of every counter. */
export function diag() {
  const c = cpu(), mi = text('/proc/meminfo') || '', kb = (k) => { const v = field(mi, k); return v === null ? null : v * 1024; };
  const r = rapl(), dom = (n) => r.find((x) => x.name === n) || null, pkg = dom('package-0') || r.find((x) => /^intel-rapl:\d+$/.test(x.id)) || null, core = dom('core');
  return {
    at: Date.now(), clk: CLK, cores: c.per.length || null, cpu: c.all, perCpu: c.per, load: c.load, freq: freq(), pressure: pressure(),
    mem: { total: kb('MemTotal'), available: kb('MemAvailable'), swapTotal: kb('SwapTotal'), swapFree: kb('SwapFree') },
    rapl: { package: pkg ? pkg.uj : null, cores: core ? core.uj : null, range: pkg ? pkg.range : null, domains: r },
    sensors: sensors(), gpus: gpus(), battery: battery(), procs: browsers()
  };
}

/** Answers GET /__diag on an http server; returns the status it sent. */
export function serveDiag(req, res) {
  if (!LOOPPEER.test(req.socket.remoteAddress || '') || !LOOPHOST.test(req.headers.host || '')) { res.writeHead(403).end('this machine only'); return 403; }
  res.writeHead(200, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' }).end(JSON.stringify(diag()));
  return 200;
}
