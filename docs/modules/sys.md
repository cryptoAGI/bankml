# `bankML/sys.rs` — memory, cores and per-process usage from `/proc`

**Code:** [`bankML/sys.rs`](../../bankML/sys.rs)

## Summary

`sys.rs` is the part of psutil (or Rust's `sysinfo`) that bankml needs, with no crates. On Linux everything comes from
`/proc`, which is what those libraries read too: total and available memory, swap, the number of cores, and each
process's resident memory and CPU time. Since 0.3.7 (unreleased) it also reads the CPU package's energy counter
(RAPL) and each GPU's load and memory from sysfs.

Callers: `bankml usage [PID …]` (CLI), `bankml serve`'s `GET /bankml/usage` (serve itself and the engine it launched),
and through that endpoint the Savante UI's Resources sliders (threads and a RAM budget) and the bankML console. The
native engine reads the energy counter around each completion (`Done::energy_j`, the metrics record) and the
available memory to size the host prompt cache; the GPU limiter reads the available memory for its share. It was
added in 0.1.8.

## Technical usage

```rust
pub struct Memory { pub total: u64, pub available: u64, pub swap_total: u64, pub swap_free: u64 }

pub fn memory() -> Option<Memory>
pub fn room() -> Option<u64>                 // what this process can still take
pub fn cap_room() -> Option<u64>             // the room left under a control group's memory cap; None without one
pub fn cores() -> usize
pub fn rss(pid: u32) -> Option<u64>
pub fn cpu_ticks(pid: u32) -> Option<u64>
pub fn ticks_per_second() -> u64
pub fn alive(pid: u32) -> bool
pub fn cpu_percent(pids: &[u32], interval: Duration) -> f64
pub fn usage_json(procs: &[(&str, u32)], interval: Duration) -> String

// 0.3.7
pub fn energy_uj() -> Option<(u64, u64)>
pub fn joules(a: (u64, u64), b: (u64, u64)) -> f64
pub struct Gpu { pub card: String, pub driver: String, pub busy_percent: Option<u64>, pub vram_used: Option<u64>,
                 pub vram_total: Option<u64>, pub gtt_used: Option<u64>, pub gtt_total: Option<u64> }
pub fn gpus() -> Vec<Gpu>
pub fn gpu_json(g: &Gpu) -> String
```

| function | source | notes |
|---|---|---|
| `memory` | `/proc/meminfo`: MemTotal, MemAvailable, SwapTotal, SwapFree | bytes; swap fields default to 0 |
| `room` | the smaller of `memory`'s MemAvailable and `cap_room` | decides the prompt cache's default size and an integrated card's share (0.4.9) |
| `cap_room` | `/proc/self/cgroup`, then `memory.max`, `memory.high`, `memory.current` and `memory.stat` of the group and every group above it (v1: `memory.limit_in_bytes`, `memory.usage_in_bytes`) | bytes this process can still take; file pages not used lately count as free. With MemAvailable it decides the lookup kernel's second copy (0.4.9) |
| `cores` | `std::thread::available_parallelism` | 1 if unknown |
| `rss` | `/proc/<pid>/status` VmRSS | bytes |
| `cpu_ticks` | `/proc/<pid>/stat` utime + stime | fields counted after the last `)`, so a command name with spaces or parentheses is safe |
| `ticks_per_second` | `sysconf(_SC_CLK_TCK)` on Linux | 100 if unavailable |
| `alive` | `/proc/<pid>` exists | |
| `cpu_percent` | change in ticks over `interval` | 100 % is one core busy; `cores × 100 %` is the machine |
| `energy_uj` | `/sys/class/powercap/intel-rapl:0/energy_uj` and `max_energy_range_uj` | µJ and the wrap value; AMD exposes it too, and it includes an APU's GPU. Root-only unless `./install.sh power` has run; otherwise `None` |
| `joules` | two `energy_uj` readings | the difference in joules, across one wrap of the counter |
| `gpus` | `/sys/class/drm/card*/device`: `gpu_busy_percent`, `mem_info_vram_*`, `mem_info_gtt_*`, the driver link | one `Gpu` per card (not its connectors); amdgpu exposes the fields, other drivers read as `None` |

`usage_json` samples the named live processes over `interval` and returns one JSON object: `source`, `cores`,
`mem_total_bytes`, `mem_available_bytes`, `swap_total_bytes`, `swap_free_bytes`, `rss_bytes` and `cpu_percent` (sums),
`interval_ms`, `processes` (`name`, `pid`, `rss_bytes`, `cpu_percent` each), and since 0.3.7 `package_watts` (RAPL
over the same interval, `null` when unreadable), `gpus` (`gpu_json` per card) and `gpu_limiter` (the GPU limiter's
state, from `gpu::worker`). Process names are escaped with `gguf::jstr`. Processes with pid 0 or not alive are left
out. A reading that is not available is `null`, never estimated.

```sh
bankml usage            # bankml itself, sampled over 0.5 s
bankml usage 1234 5678  # the given pids; a non-numeric argument is an error (exit 1)
curl -s 127.0.0.1:18093/bankml/usage   # on a running bankml serve (default listen address)
```

For the endpoint, `serve` samples itself and its `llama-server` child over 250 ms, and takes at most one sample per
second however many clients poll, so a poll never holds a connection for the sampling time.

## How it is verified

- `reads_this_machine_and_this_process`: memory total positive and available ≤ total, at least one core, this
  process's RSS and ticks readable, `alive`, ticks per second ≥ 1.
- `stat_with_spaces_and_parens_in_the_name`: a `/proc/<pid>/stat` line whose command is `a (b) c` parses to the right
  utime + stime.
- `busy_loop_is_seen_as_cpu`: a spinning thread reads above 30 % over 400 ms; `usage_json` produces a well-formed
  object naming the process.
- `energy_counter_wraps` (0.3.7): 1.0 → 3.5 J reads 2.5 J; a counter that wraps from 9.5 J at a 10 J range to 0.5 J
  reads 1.0 J.
- `gpus_and_power_are_reported_or_null` (0.3.7): `usage_json` carries `package_watts` and `gpus`; each card is named
  `card…`, and VRAM used never exceeds the total.

## Advantages and efficiency

- **No crate for a small job.** The readings are a handful of `/proc` files and one libc call (`sysconf`), declared
  by hand, so `Cargo.toml`'s `[dependencies]` stays empty.
- **One sampling window for all processes.** `usage_json` reads every process's ticks before and after a single
  sleep, rather than sleeping per process.
- **Robust parsing.** Missing files or fields give `None` (or 0 in the JSON) rather than a panic; the `stat` parser is
  anchored on the last `)`, as the kernel's format requires.
- **Practice.** `unsafe` is a single `sysconf` call behind `ticks_per_second`, with a fallback when it fails.

## Limitations

- Linux only in practice: every reading comes from `/proc` or `/sys`. On other systems `memory`, `rss`, `cpu_ticks`
  and `energy_uj` return `None`, `gpus` is empty, and `ticks_per_second` falls back to 100.
- Since 0.4.6 `Energy::now` / `until` read the package and its cores' domain together, and `usage_json` adds `core_watts` and
  `battery_watts`. `core_watts` is `null` on AMD, where Linux reads the first core's counter alone. The battery reads only while the machine runs on it. An integrated GPU has no counter of its own: package
  less cores holds it together with the memory controller.
- Since 0.4.91 `usage_json` also says why a power reading is missing: `package_sensor` is `ok`, `locked` (only root may read the
  counter: run `./install.sh power`) or `none`; `power_source` is `mains`, `battery` or `null`, and `battery_percent` the charge. A mouse's
  or headset's battery is left out.
- After 0.4.93 it says why the other two meters read nothing as well. `core_sensor` is `ok`, `one-core` (AMD: Linux reads
  the first core's counter alone, so `core_watts` stays `null`), `locked` or `none`. `battery_sensor` is `ok`, `mains` (not
  discharging, so it measures nothing), `silent` (discharging, with neither power nor current reported) or `none`. A
  mouse's or headset's battery is now left out of `battery_watts` too; before, one that reported power was added to it.
- The energy is the CPU package's (RAPL domain 0), not the process's; it reads only after `./install.sh power`
  (opt-in, the only step that uses sudo), because the kernel keeps the counter root-only since PLATYPUS
  (CVE-2020-8694). GPU readings come only from drivers that expose amdgpu's sysfs files.
- CPU % is a sample over the given interval, so each call blocks for that interval.
- It reports what the processes use; it does not set limits. Fixed-resource benchmarks use [`testing/pinned.sh`](../../testing/pinned.sh)
  (cores pinned, memory capped in a cgroup).

## See also

- [bankml.md](bankml.md), [par.md](par.md)
- [../usage.md](../usage.md) §13 (commands, ports, environment), [../PERFORMANCE.md](../PERFORMANCE.md),
  [../TODO.md](../TODO.md) (Resources sliders), [metrics.md](metrics.md), [gpu.md](gpu.md), [native.md](native.md)
- Since the release after 0.4.93 `Energy::now` reads every processor package (`intel-rapl:0` … `:7`, a zone named
  `package-N`), each with its own wrap value, and `until` adds them: a two-socket machine used to report the first
  package alone. A platform zone (`psys`) is left out, since it would count the packages twice. Test:
  `every_processor_package_is_counted`. `testing/measure_check.py` compares the joules and watts with the counter read
  outside the engine.
