# `hf/space/meter.js` + `tools/diag.mjs`: the meter for work in a page

**Code:** [`hf/space/meter.js`](../../hf/space/meter.js) · [`tools/diag.mjs`](../../tools/diag.mjs) · [`tools/serve-space.mjs`](../../tools/serve-space.mjs)

## Summary

bankML's joule meter ([sys.md](sys.md), [metrics.md](metrics.md)) measures the engine from inside `bankml serve`. Work
done in a browser page, such as browseML's answers, has no such vantage point: a browser tells a page neither its CPU
nor its memory nor its power. The page is client-side, and so is the machine that runs it. The local server that
serves the page reads the machine's counters and answers `GET /__diag`; `meter.js` in the page takes their differences.

## What `/__diag` answers (`diag.mjs`)

Cumulative counters and levels only; the page takes the differences, so the server keeps no state.

| field | from |
|---|---|
| `cpu.total`, `cpu.idle` (idle + iowait), `cores`, `clk` | `/proc/stat`, `getconf CLK_TCK` |
| `mem.total`, `available`, `swapTotal`, `swapFree` | `/proc/meminfo` |
| `rapl.package`, `rapl.cores`, `rapl.range` (µJ; the wrap handled in the page) | `/sys/class/powercap/intel-rapl:0[:0]` |
| `battery.status`, `battery.watts` (only when discharging) | `/sys/class/power_supply/BAT*` |
| `procs[]`: `pid`, `comm`, `ticks`, `rss`, `workers[]` (`tid`, `ticks`) | `/proc/<pid>/stat`, `/proc/<pid>/task/<tid>/stat`, browser processes only |

Guards: it answers only a loopback peer that asks with a loopback `Host` (a DNS-rebinding page gets 403). It sends
names only, never command lines. A counter it cannot read is `null`.

## What the meter reads (`meter.js`)

- **The work's threads.** Chromium names a page's Web Worker threads `DedicatedWorker`. The meter takes the busiest one
  and, with `allThreads`, every one of that page's process. browseML's threaded builds run several. This is the
  advance over `sys.rs`, which measures a whole process.
- **Memory.** The page process's RSS and its peak, the machine's available memory and swap (amber below a tenth), and
  the worker's WebAssembly memory, which only grows, so its size at the end is its peak.
- **Energy.** The chip's watts and joules: the whole package, not the work alone, as `metrics.rs` says of its own.
- **What the browser reports.** The page's heap (Chromium), Compute Pressure, and the device's CPUs and memory.
- **The bar.** It moves with the work, not with a clock. The stripe advances by each working thread's share of its core,
  so it slows when the machine starves the work. A second run of the same input fills against the first run's
  CPU-seconds.

```js
const m = DVMeter.start({ key: "browseml:" + model + ":" + threads, noun: "engine", allThreads: true });
// … the work …
const s = m.stop({ wasmBytes });   // { wall_s, cpu_s, joules, watts, peakRss, peakUsed, swapPeak, wasm, measured }
DVMeter.lines(s);                  // the log lines
```

## In the page alone (2026-12-22, later)

On any host, Hugging Face included, the meter now reads what a browser tells a page:
- the page's whole memory, its workers included (`measureUserAgentSpecificMemory`; the Space is cross-origin isolated);
- the engine's WebAssembly memory, live;
- the Compute Pressure state;
- the time long tasks blocked the main thread;
- the battery's change over the answer;
- the writing pace in tokens per second against the last answer, which also drives the bar's stripe.

The answer line and the dashboard card ("This computer, measured in the page") show them. Electricity stays "a page
cannot read it".

## More from `/__diag`, in pure Node.js

`diag.mjs` uses `fs` only: no child processes, and USER_HZ is fixed at 100. It now also reads:
- every RAPL domain and every hwmon sensor (temperatures, power, clocks, fans);
- each CPU's clock, the load average, and pressure stall information;
- `gpu_busy_percent`;
- the page process's threads, context switches and I/O.

A reading takes about 30 ms, so the meter asks once a second.

**browseML's share of the chip's power**, attributed by CPU time: its threads' ticks over every CPU's busy ticks in the
same interval, times the chip's watts, summed over the answer. It is labelled an attribution, never a reading. In a
synthetic test with two busy workers it came to 70 % of the CPU work, 21.2 J of the chip's 29.5 J.

## One file, two homes

`meter.js` and `diag.mjs` are byte-identical with DeltaVerse's `contract.deployer/meter.js` and `scripts/diag.mjs`,
where they measure solc compiling a contract in the page. An advance in one home is made in the other, in the same
change. To check:

```sh
tools/meter-sync.sh ~/DeltaVerse
```

## How it is verified

Checked on 2026-12-22 on a 4-core machine with 5.7 GB of RAM, in Brave:
- **The deployer's compile of BankonPythai:** the compiler thread at 96–97 % of one core, 1.8 CPU-s in 2.2 s,
  13.1 J, the WebAssembly memory 16 → 23 MB.
- **This page, served by `serve-space.mjs`:** `crossOriginIsolated` true, so browseML's threads stay on. Two
  workers each busy for 4.5 s were measured as 8.1 CPU-s over 2 threads. The rest is the start before the first
  sample, at 500 ms intervals. No console errors.
