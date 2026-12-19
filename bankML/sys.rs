// SPDX-License-Identifier: MIT OR Apache-2.0
//! System and process readings from `/proc` and `/sys`, with no crates: memory, cores, per-process RSS and
//! CPU time, the CPU package's RAPL energy counter, and per-GPU load and memory. Used by `bankml usage`,
//! `bankml serve` (`GET /bankml/usage`) and the native engine. Readings that are unavailable are `None`
//! (`null` in JSON), never estimated.
//!
//! Details: docs/modules/sys.md.

use std::path::Path;
use std::time::{Duration, Instant};

/// System memory and swap, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Memory {
    pub total: u64,
    pub available: u64,
    pub swap_total: u64,
    pub swap_free: u64,
}

/// One kB-valued field of a `/proc` `key: value` table, in bytes.
fn field_kb(text: &str, key: &str) -> Option<u64> {
    text.lines().find_map(|l| {
        let rest = l.strip_prefix(key)?.strip_prefix(':')?;
        rest.split_whitespace().next()?.parse::<u64>().ok().map(|kb| kb * 1024)
    })
}

/// `/proc/meminfo`: MemTotal and MemAvailable required; swap fields default to 0.
pub fn memory() -> Option<Memory> {
    let t = std::fs::read_to_string("/proc/meminfo").ok()?;
    Some(Memory {
        total: field_kb(&t, "MemTotal")?,
        available: field_kb(&t, "MemAvailable")?,
        swap_total: field_kb(&t, "SwapTotal").unwrap_or(0),
        swap_free: field_kb(&t, "SwapFree").unwrap_or(0),
    })
}

/// The memory this process can still take, in bytes: what the machine has available, or less where a control group
/// (a container, a systemd unit) caps it.
pub fn room() -> Option<u64> {
    let free = memory()?.available;
    Some(cap_room().map_or(free, |c| c.min(free)))
}

/// The room left under the memory cap this process runs under, in bytes; `None` without a cap.
pub fn cap_room() -> Option<u64> {
    group_room(&std::fs::read_to_string("/proc/self/cgroup").ok()?, Path::new("/sys/fs/cgroup"))
}

/// The least room left by the memory caps of this process's control group and every group above it; `None` without a
/// cap. `groups` is `/proc/self/cgroup`, `root` where the hierarchies are mounted (cgroup v2, or v1's `memory`).
///
/// In a container the path may be the host's and not exist here; its own cap is then at the mount's root, which the
/// walk reaches. Room is the cap less what is in use, where file pages not used lately count as free.
fn group_room(groups: &str, root: &Path) -> Option<u64> {
    let number = |p: &Path| std::fs::read_to_string(p).ok()?.trim().parse::<u64>().ok();
    let room = |dir: &Path, caps: &[&str], used: &str, idle: &str| {
        let cap = caps.iter().filter_map(|c| number(&dir.join(c))).min()?;
        let stat = std::fs::read_to_string(dir.join("memory.stat")).unwrap_or_default();
        let idle = stat.lines().find_map(|l| l.strip_prefix(idle)?.strip_prefix(' ')?.trim().parse::<u64>().ok()).unwrap_or(0);
        Some(cap.saturating_sub(number(&dir.join(used))?.saturating_sub(idle)))
    };
    groups.lines().filter_map(|l| {
        let mut f = l.splitn(3, ':').skip(1);
        let (kind, path) = (f.next()?, f.next()?);
        let v1 = kind.split(',').any(|k| k == "memory");
        if !v1 && !kind.is_empty() {
            return None;
        }
        let top = if v1 { root.join("memory") } else { root.to_path_buf() };
        Path::new(path.trim_start_matches('/')).ancestors().filter_map(|a| {
            let dir = top.join(a);
            if v1 {
                room(&dir, &["memory.limit_in_bytes"], "memory.usage_in_bytes", "total_inactive_file")
            } else {
                room(&dir, &["memory.max", "memory.high"], "memory.current", "inactive_file")
            }
        }).min()
    }).min()
}

/// The CPU's name and the current clock of each logical CPU in MHz.
///
/// x86 names itself in `/proc/cpuinfo` (`model name`) and lists `cpu MHz`; ARM usually does neither (found by the
/// aarch64 CI runner). There the name comes from `Hardware`, then the device tree's model, then the implementer and
/// part codes; the clocks from each CPU's `cpufreq/scaling_cur_freq` (kHz). What none of them gives stays absent.
pub fn cpu() -> (Option<String>, Vec<f64>) {
    let t = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();
    let field = |key: &str| t.lines().find(|l| l.split(':').next().is_some_and(|k| k.trim() == key))
        .and_then(|l| l.split_once(':')).map(|(_, v)| v.trim().to_string()).filter(|v| !v.is_empty());
    let name = field("model name").or_else(|| field("Hardware"))
        .or_else(|| std::fs::read_to_string("/proc/device-tree/model").ok().map(|m| m.trim_end_matches('\0').trim().to_string()).filter(|m| !m.is_empty()))
        .or_else(|| match (field("CPU implementer"), field("CPU part")) {
            (Some(i), Some(p)) => Some(format!("CPU implementer {i}, part {p}")),
            _ => None,
        });
    let mut mhz: Vec<f64> = t.lines().filter(|l| l.starts_with("cpu MHz")).filter_map(|l| l.split_once(':')?.1.trim().parse::<f64>().ok()).collect();
    if mhz.is_empty() {
        mhz = (0..cores()).filter_map(|c| std::fs::read_to_string(format!("/sys/devices/system/cpu/cpu{c}/cpufreq/scaling_cur_freq")).ok()?
            .trim().parse::<f64>().ok().map(|khz| khz / 1000.0)).collect();
    }
    (name, mhz)
}

/// The filesystem holding `path`: (total bytes, bytes available to this user), from `statvfs(3)`.
pub fn disk(path: &Path) -> Option<(u64, u64)> {
    #[repr(C)]
    struct StatVfs {
        bsize: u64, frsize: u64, blocks: u64, bfree: u64, bavail: u64, files: u64, ffree: u64, favail: u64,
        fsid: u64, flag: u64, namemax: u64, spare: [i32; 6],
    }
    extern "C" {
        fn statvfs(path: *const std::ffi::c_char, buf: *mut StatVfs) -> std::ffi::c_int;
    }
    let c = std::ffi::CString::new(path.as_os_str().as_encoded_bytes()).ok()?;
    let mut s = std::mem::MaybeUninit::<StatVfs>::uninit();
    // SAFETY: a NUL-terminated path and a buffer of glibc's x86-64/aarch64 `struct statvfs` layout (11 words, 6 ints)
    if unsafe { statvfs(c.as_ptr(), s.as_mut_ptr()) } != 0 {
        return None;
    }
    // SAFETY: statvfs returned 0, so it filled the buffer
    let s = unsafe { s.assume_init() };
    Some((s.blocks * s.frsize, s.bavail * s.frsize))
}

/// A process's storage I/O so far (`/proc/<pid>/io`): bytes read from and written to the block layer.
pub fn io(pid: u32) -> Option<(u64, u64)> {
    let t = std::fs::read_to_string(format!("/proc/{pid}/io")).ok()?;
    let f = |k: &str| t.lines().find_map(|l| l.strip_prefix(k)?.trim().parse::<u64>().ok());
    Some((f("read_bytes:")?, f("write_bytes:")?))
}

/// Available parallelism; 1 if unknown.
pub fn cores() -> usize {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1)
}

/// Resident memory of a process in bytes (`/proc/<pid>/status` VmRSS).
pub fn rss(pid: u32) -> Option<u64> {
    field_kb(&std::fs::read_to_string(format!("/proc/{pid}/status")).ok()?, "VmRSS")
}

/// utime + stime of a process in clock ticks, from `/proc/<pid>/stat`. The command name (field 2) may
/// contain spaces and parentheses, so fields are counted after the last `)`.
pub fn cpu_ticks(pid: u32) -> Option<u64> {
    parse_ticks(&std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?)
}

fn parse_ticks(stat: &str) -> Option<u64> {
    let rest = &stat[stat.rfind(')')? + 1..];
    let f: Vec<&str> = rest.split_whitespace().collect();
    // after `)`: state is index 0; utime (field 14 of the full line) is index 11, stime index 12
    Some(f.get(11)?.parse::<u64>().ok()? + f.get(12)?.parse::<u64>().ok()?)
}

/// Clock ticks per second (`sysconf(_SC_CLK_TCK)`; 100 on Linux in practice).
pub fn ticks_per_second() -> u64 {
    #[cfg(target_os = "linux")]
    {
        use std::os::raw::{c_int, c_long};
        extern "C" {
            fn sysconf(name: c_int) -> c_long;
        }
        let v = unsafe { sysconf(2) } as i64; // _SC_CLK_TCK
        if v > 0 {
            return v as u64;
        }
    }
    100
}

/// Whether `/proc/<pid>` exists.
pub fn alive(pid: u32) -> bool {
    Path::new(&format!("/proc/{pid}")).exists()
}

/// CPU % of a set of processes over `interval` (100 % = one core).
pub fn cpu_percent(pids: &[u32], interval: Duration) -> f64 {
    let sum = |pids: &[u32]| pids.iter().filter_map(|&p| cpu_ticks(p)).sum::<u64>();
    let (a, t) = (sum(pids), Instant::now());
    std::thread::sleep(interval);
    let b = sum(pids);
    let secs = t.elapsed().as_secs_f64().max(1e-3);
    b.saturating_sub(a) as f64 / ticks_per_second() as f64 / secs * 100.0
}

/// The RAPL package energy counter in µJ and its wrap value (`max_energy_range_uj`), when readable.
/// The counter is root-only unless `./install.sh power` has run; otherwise `None`.
pub fn energy_uj() -> Option<(u64, u64)> {
    rapl(Path::new("/sys/class/powercap/intel-rapl:0"))
}

fn rapl(base: &Path) -> Option<(u64, u64)> {
    let read = |f: &str| std::fs::read_to_string(base.join(f)).ok()?.trim().parse::<u64>().ok();
    Some((read("energy_uj")?, read("max_energy_range_uj").unwrap_or(u64::MAX)))
}

/// Whether RAPL's `core` domain counts every core. Intel's does. AMD keeps one counter per core and Linux reads the
/// first core's: on a Ryzen 3 3200U it gave 1.9 W with core 0 busy and 0.08 W with core 1 busy.
fn core_domain_is_whole() -> bool {
    static INTEL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *INTEL.get_or_init(|| std::fs::read_to_string("/proc/cpuinfo").is_ok_and(|t| t.contains("GenuineIntel")))
}

/// The energy counters at one moment: the whole package, and its CPU cores alone. Package − cores is everything else on
/// the chip: an integrated GPU, the memory controller, the fabric.
///
/// A machine with several processors has one package counter each (`intel-rapl:0`, `intel-rapl:1`, …): every one is
/// read, each with its own wrap value, and the joules are their sum (0.4.94; before it only the first was read, so a
/// two-socket server reported half).
#[derive(Debug, Clone, Copy, Default)]
pub struct Energy {
    package: [Option<(u64, u64)>; MAX_PACKAGES],
    cores: [Option<(u64, u64)>; MAX_PACKAGES],
}

/// Processor packages read; a machine with more reports the first eight.
pub const MAX_PACKAGES: usize = 8;

impl Energy {
    pub fn now() -> Self {
        Self::at(Path::new("/sys/class/powercap"), core_domain_is_whole())
    }
    fn at(base: &Path, whole_cores: bool) -> Self {
        let mut e = Energy::default();
        for i in 0..MAX_PACKAGES {
            let dir = base.join(format!("intel-rapl:{i}"));
            // a top-level zone that is not a processor (`psys`, the whole platform) would count the packages twice
            if i > 0 && !std::fs::read_to_string(dir.join("name")).is_ok_and(|n| n.trim().starts_with("package")) {
                continue;
            }
            e.package[i] = rapl(&dir);
            let sub = base.join(format!("intel-rapl:{i}:0"));
            let is_core = std::fs::read_to_string(sub.join("name")).is_ok_and(|n| n.trim() == "core");
            e.cores[i] = if is_core && whole_cores { rapl(&sub) } else { None };
        }
        e
    }
    /// How many package counters were read.
    pub fn packages(&self) -> usize {
        self.package.iter().flatten().count()
    }
    /// Joules from `self` to `later`: (packages, their CPU cores); `None` where no counter is readable at both moments.
    pub fn until(&self, later: &Energy) -> (Option<f64>, Option<f64>) {
        let d = |a: &[Option<(u64, u64)>], b: &[Option<(u64, u64)>]| {
            let each: Vec<f64> = a.iter().zip(b).filter_map(|(a, b)| a.zip(*b).map(|(a, b)| joules(a, b))).collect();
            (!each.is_empty()).then(|| each.iter().sum())
        };
        (d(&self.package, &later.package), d(&self.cores, &later.cores))
    }
}

/// What the whole computer draws from its battery, in watts: the screen, memory, disk and losses included. `None` on
/// mains power, where the battery measures nothing, and without a battery.
pub fn battery_watts() -> Option<f64> {
    battery(Path::new("/sys/class/power_supply")).0
}

/// Why the battery reads or not: `ok`, `mains` (it is not discharging, so it measures nothing), `silent` (discharging,
/// but it reports neither power nor current), `none` (the computer has no battery).
pub fn battery_sensor() -> &'static str {
    battery(Path::new("/sys/class/power_supply")).1
}

/// The watts and the reason together. A mouse's or headset's battery (`scope` = `Device`) is not the computer's: it is
/// left out of the sum, as `supply` leaves it out of the charge.
fn battery(base: &Path) -> (Option<f64>, &'static str) {
    let (mut sum, mut any, mut discharging) = (None, false, false);
    for e in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let read = |f: &str| std::fs::read_to_string(e.path().join(f)).ok();
        if !read("type").is_some_and(|t| t.trim() == "Battery") || read("scope").is_some_and(|s| s.trim() == "Device") {
            continue;
        }
        any = true;
        if read("status").is_some_and(|s| s.trim() == "Discharging") {
            discharging = true;
            let n = |f: &str| read(f)?.trim().parse::<f64>().ok();
            // µW; a battery that reports current instead gives µA and µV
            let w = n("power_now").map(|p| p / 1e6).or_else(|| Some(n("current_now")? * n("voltage_now")? / 1e12));
            if let Some(w) = w.filter(|w| *w > 0.0) {
                sum = Some(sum.unwrap_or(0.0) + w);
            }
        }
    }
    (sum, if sum.is_some() { "ok" } else if discharging { "silent" } else if any { "mains" } else { "none" })
}

/// Why the cores' part of the package reads or not: `ok`, `one-core` (an AMD processor: Linux reads the first core's
/// counter alone, so it is not reported), `locked` (only root may read it), `none` (no such counter).
pub fn core_sensor() -> &'static str {
    core_sensor_at(Path::new("/sys/class/powercap"), core_domain_is_whole())
}

fn core_sensor_at(base: &Path, whole_cores: bool) -> &'static str {
    let sub = base.join("intel-rapl:0:0");
    if !std::fs::read_to_string(sub.join("name")).is_ok_and(|n| n.trim() == "core") {
        "none"
    } else if !whole_cores {
        "one-core"
    } else {
        sensor(&sub)
    }
}

/// Why the package counter reads or not: `ok`, `locked` (there, but only root may read it), `none`.
pub fn package_sensor() -> &'static str {
    sensor(Path::new("/sys/class/powercap/intel-rapl:0"))
}

fn sensor(base: &Path) -> &'static str {
    if rapl(base).is_some() { "ok" } else if base.join("energy_uj").exists() { "locked" } else { "none" }
}

/// What feeds the computer, `mains` or `battery`, and the battery's charge in percent; `None` where Linux does not say.
/// A battery that only powers a mouse or a headset (`scope` = `Device`) is not the computer's.
pub fn power_supply() -> (Option<&'static str>, Option<u64>) {
    supply(Path::new("/sys/class/power_supply"))
}

fn supply(base: &Path) -> (Option<&'static str>, Option<u64>) {
    let (mut mains, mut battery, mut charge) = (false, false, None);
    for e in std::fs::read_dir(base).into_iter().flatten().flatten() {
        let read = |f: &str| std::fs::read_to_string(e.path().join(f)).map(|s| s.trim().to_string()).unwrap_or_default();
        if read("scope") == "Device" {
            continue;
        }
        if read("type") == "Battery" {
            battery |= read("status") == "Discharging";
            charge = charge.or(read("capacity").parse().ok());
        } else {
            mains |= read("online") == "1";
        }
    }
    (if battery { Some("battery") } else if mains { Some("mains") } else { None }, charge)
}

/// Joules between two `energy_uj` readings, across one wrap of the counter.
pub fn joules(a: (u64, u64), b: (u64, u64)) -> f64 {
    let d = if b.0 >= a.0 { b.0 - a.0 } else { b.0 + (a.1 - a.0) };
    d as f64 / 1e6
}

/// One GPU's readings from sysfs; a field the driver does not expose is `None`.
#[derive(Debug, Clone, Default)]
pub struct Gpu {
    pub card: String,
    pub driver: String,
    pub busy_percent: Option<u64>,
    pub vram_used: Option<u64>,
    pub vram_total: Option<u64>,
    pub gtt_used: Option<u64>,
    pub gtt_total: Option<u64>,
}

/// Every DRM card with a device (`card0`, `card1`, …; not its connectors).
pub fn gpus() -> Vec<Gpu> {
    let mut out = Vec::new();
    let Ok(rd) = std::fs::read_dir("/sys/class/drm") else { return out };
    let mut names: Vec<String> = rd.flatten().map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.starts_with("card") && n[4..].chars().all(|c| c.is_ascii_digit())).collect();
    names.sort();
    for n in names {
        let dev = Path::new("/sys/class/drm").join(&n).join("device");
        let num = |f: &str| std::fs::read_to_string(dev.join(f)).ok()?.trim().parse::<u64>().ok();
        let driver = std::fs::read_link(dev.join("driver")).ok().and_then(|p| p.file_name().map(|f| f.to_string_lossy().into_owned())).unwrap_or_default();
        out.push(Gpu { card: n, driver, busy_percent: num("gpu_busy_percent"), vram_used: num("mem_info_vram_used"), vram_total: num("mem_info_vram_total"),
                       gtt_used: num("mem_info_gtt_used"), gtt_total: num("mem_info_gtt_total") });
    }
    out
}

fn opt(v: Option<u64>) -> String {
    v.map(|x| x.to_string()).unwrap_or_else(|| "null".into())
}

/// One `Gpu` as a JSON object; missing fields are `null`.
pub fn gpu_json(g: &Gpu) -> String {
    format!("{{\"card\": {}, \"driver\": {}, \"busy_percent\": {}, \"vram_used_bytes\": {}, \"vram_total_bytes\": {}, \"gtt_used_bytes\": {}, \"gtt_total_bytes\": {}}}",
            crate::gguf::jstr(&g.card), crate::gguf::jstr(&g.driver), opt(g.busy_percent), opt(g.vram_used), opt(g.vram_total), opt(g.gtt_used), opt(g.gtt_total))
}

/// A JSON snapshot for the named processes over one `interval`: memory, cores, per-process RSS and CPU %,
/// package power (RAPL; `null` when unreadable), each GPU's readings and the GPU limiter state.
/// Processes with pid 0 or not alive are omitted.
pub fn usage_json(procs: &[(&str, u32)], interval: Duration) -> String {
    let live: Vec<(&str, u32)> = procs.iter().copied().filter(|&(_, p)| p > 0 && alive(p)).collect();
    let before: Vec<Option<u64>> = live.iter().map(|&(_, p)| cpu_ticks(p)).collect();
    let e0 = Energy::now();
    let t = Instant::now();
    std::thread::sleep(interval);
    let secs = t.elapsed().as_secs_f64().max(1e-3);
    let (package, cores_j) = e0.until(&Energy::now());
    let w = |v: Option<f64>| v.map(|x| format!("{x:.2}")).unwrap_or_else(|| "null".into());
    let (watts, core_watts, battery) = (w(package.map(|j| j / secs)), w(cores_j.map(|j| j / secs)), w(battery_watts()));
    let (source, charge) = power_supply();
    let hz = ticks_per_second() as f64;
    let mut rows = Vec::new();
    let (mut rss_sum, mut cpu_sum) = (0u64, 0.0);
    for (i, &(name, pid)) in live.iter().enumerate() {
        let r = rss(pid).unwrap_or(0);
        let c = match (before[i], cpu_ticks(pid)) {
            (Some(a), Some(b)) => b.saturating_sub(a) as f64 / hz / secs * 100.0,
            _ => 0.0,
        };
        rss_sum += r;
        cpu_sum += c;
        rows.push(format!("{{\"name\": {}, \"pid\": {pid}, \"rss_bytes\": {r}, \"cpu_percent\": {c:.1}}}", crate::gguf::jstr(name)));
    }
    let m = memory().unwrap_or_default();
    format!(
        "{{\"source\": \"bankml sys.rs (/proc)\", \"cores\": {}, \"mem_total_bytes\": {}, \"mem_available_bytes\": {}, \"swap_total_bytes\": {}, \
         \"swap_free_bytes\": {}, \"rss_bytes\": {rss_sum}, \"cpu_percent\": {cpu_sum:.1}, \"interval_ms\": {}, \"processes\": [{}], \
         \"package_watts\": {watts}, \"core_watts\": {core_watts}, \"battery_watts\": {battery}, \"package_sensor\": \"{}\", \
         \"core_sensor\": \"{}\", \"battery_sensor\": \"{}\", \"power_source\": {}, \"battery_percent\": {}, \"gpus\": [{}], \"gpu_limiter\": {}}}",
        cores(), m.total, m.available, m.swap_total, m.swap_free, interval.as_millis(), rows.join(", "),
        package_sensor(), core_sensor(), battery_sensor(), source.map(crate::gguf::jstr).unwrap_or_else(|| "null".into()), opt(charge),
        gpus().iter().map(gpu_json).collect::<Vec<_>>().join(", "), crate::gpu::worker::status_json()
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_this_machine_and_this_process() {
        let m = memory().expect("/proc/meminfo");
        assert!(m.total > 0 && m.available <= m.total);
        assert!(cores() >= 1);
        let me = std::process::id();
        assert!(rss(me).unwrap() > 0 && cpu_ticks(me).is_some() && alive(me));
        assert!(ticks_per_second() >= 1);
    }

    #[test]
    fn a_control_groups_cap_is_the_room() {
        let root = std::env::temp_dir().join(format!("bankml-cgroup-{}", std::process::id()));
        let put = |dir: &str, files: &[(&str, &str)]| {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            files.iter().for_each(|(f, t)| std::fs::write(root.join(dir).join(f), t).unwrap());
        };
        put("a/b", &[("memory.max", "max\n"), ("memory.high", "max\n"), ("memory.current", "50\n")]);
        assert_eq!(group_room("0::/a/b\n", &root), None);
        // the cap of a group above holds; its idle file pages count as free
        put("a", &[("memory.max", "1000\n"), ("memory.current", "700\n"), ("memory.stat", "anon 1\ninactive_file 200\n")]);
        assert_eq!(group_room("0::/a/b\n", &root), Some(500));
        // `memory.high` holds where it is lower, and use above a cap leaves no room
        put("a/b", &[("memory.high", "40\n")]);
        assert_eq!(group_room("0::/a/b\n", &root), Some(0));
        // a container that sees the host's path: its own cap is at the mount's root
        put("", &[("memory.max", "900\n"), ("memory.current", "100\n")]);
        assert_eq!(group_room("0::/docker/not-here\n", &root), Some(800));
        // cgroup v1, beside a controller that says nothing of memory
        put("memory/c", &[("memory.limit_in_bytes", "600\n"), ("memory.usage_in_bytes", "300\n"), ("memory.stat", "total_inactive_file 100\n")]);
        assert_eq!(group_room("5:cpu,cpuacct:/c\n4:memory:/c\n", &root), Some(400));
        assert_eq!(group_room("", &root), None);
        std::fs::remove_dir_all(&root).unwrap();
        assert!(room().unwrap() <= memory().unwrap().total);
    }

    #[test]
    fn cpu_disk_and_io_are_read_or_none() {
        let (name, mhz) = cpu();
        assert!(name.is_some_and(|n| !n.is_empty()) && mhz.iter().all(|m| *m > 0.0));
        let (total, avail) = disk(Path::new("/")).expect("statvfs /");
        assert!(total > 0 && avail <= total);
        assert!(disk(Path::new("/no/such/place")).is_none());
        let (r, w) = io(std::process::id()).expect("/proc/self/io");
        assert!(r < u64::MAX && w < u64::MAX);
    }

    #[test]
    fn package_and_cores_are_measured_or_none() {
        let at = |p, c| {
            let mut e = Energy::default();
            (e.package[0], e.cores[0]) = (p, c);
            e
        };
        let r = u64::MAX;
        assert_eq!(at(Some((0, r)), Some((0, r))).until(&at(Some((9_000_000, r)), Some((6_000_000, r)))), (Some(9.0), Some(6.0)));
        assert_eq!(at(Some((0, r)), None).until(&at(Some((9_000_000, r)), Some((1, r)))), (Some(9.0), None));
        assert_eq!(at(None, None).until(&at(None, None)), (None, None));
        assert!(battery_watts().is_none_or(|w| w > 0.0));
    }

    #[test]
    fn every_processor_package_is_counted() {
        let root = std::env::temp_dir().join(format!("bankml-rapl-{}", std::process::id()));
        let zone = |dir: &str, name: &str, uj: u64, range: u64| {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            for (f, v) in [("name", name.to_string()), ("energy_uj", uj.to_string()), ("max_energy_range_uj", range.to_string())] {
                std::fs::write(root.join(dir).join(f), v + "\n").unwrap();
            }
        };
        // two sockets, a core zone under each, and a platform zone that must not be added to them
        let write = |p0, c0, p1, c1| {
            zone("intel-rapl:0", "package-0", p0, 10_000_000);
            zone("intel-rapl:0:0", "core", c0, 10_000_000);
            zone("intel-rapl:1", "package-1", p1, 10_000_000);
            zone("intel-rapl:1:0", "core", c1, 10_000_000);
            zone("intel-rapl:2", "psys", p0 + p1 + 5_000_000, 100_000_000);
        };
        write(1_000_000, 500_000, 9_500_000, 2_000_000);
        let a = Energy::at(&root, true);
        write(4_000_000, 1_500_000, 500_000, 2_250_000); // the second package's counter wrapped on the way
        let b = Energy::at(&root, true);
        assert_eq!((a.packages(), a.until(&b)), (2, (Some(3.0 + 1.0), Some(1.0 + 0.25))));
        // AMD's core counter is one core's: it is left out, the packages still add up
        assert_eq!(Energy::at(&root, false).until(&b), (Some(0.0), None));
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(Energy::at(&root, true).packages(), 0);
    }

    #[test]
    fn energy_counter_wraps() {
        assert_eq!(joules((1_000_000, 10_000_000), (3_500_000, 10_000_000)), 2.5);
        // wrapped: from 9.5 J up to the 10 J range, then on to 0.5 J
        assert_eq!(joules((9_500_000, 10_000_000), (500_000, 10_000_000)), 1.0);
    }

    #[test]
    fn the_sensor_and_the_supply_say_why() {
        let root = std::env::temp_dir().join(format!("bankml-supply-{}", std::process::id()));
        let put = |dir: &str, files: &[(&str, &str)]| {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            files.iter().for_each(|(f, t)| std::fs::write(root.join(dir).join(f), t).unwrap());
        };
        assert_eq!((supply(&root), sensor(&root)), ((None, None), "none"));
        put("mouse", &[("type", "Battery\n"), ("scope", "Device\n"), ("status", "Discharging\n"), ("capacity", "5\n")]);
        assert_eq!(supply(&root), (None, None));
        put("AC", &[("type", "Mains\n"), ("online", "1\n")]);
        put("BAT0", &[("type", "Battery\n"), ("status", "Full\n"), ("capacity", "100\n")]);
        assert_eq!(supply(&root), (Some("mains"), Some(100)));
        put("AC", &[("online", "0\n")]);
        put("BAT0", &[("status", "Discharging\n"), ("capacity", "83\n")]);
        assert_eq!(supply(&root), (Some("battery"), Some(83)));
        // a counter that cannot be read (a directory stands in for the root-only file) is locked, not absent
        std::fs::create_dir_all(root.join("rapl/energy_uj")).unwrap();
        assert_eq!(sensor(&root.join("rapl")), "locked");
        std::fs::remove_dir_all(root.join("rapl/energy_uj")).unwrap();
        put("rapl", &[("energy_uj", "12\n")]);
        assert_eq!(sensor(&root.join("rapl")), "ok");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn the_cores_and_the_battery_say_why() {
        let root = std::env::temp_dir().join(format!("bankml-why-{}", std::process::id()));
        let put = |dir: &str, files: &[(&str, &str)]| {
            std::fs::create_dir_all(root.join(dir)).unwrap();
            files.iter().for_each(|(f, t)| std::fs::write(root.join(dir).join(f), t).unwrap());
        };
        // no battery; then a mouse's alone, which is not the computer's even while it discharges with a reading
        assert_eq!(battery(&root), (None, "none"));
        put("mouse", &[("type", "Battery\n"), ("scope", "Device\n"), ("status", "Discharging\n"), ("power_now", "900000\n")]);
        assert_eq!(battery(&root), (None, "none"));
        put("BAT0", &[("type", "Battery\n"), ("status", "Full\n"), ("power_now", "0\n")]);
        assert_eq!(battery(&root), (None, "mains"));
        put("BAT0", &[("status", "Discharging\n")]);
        assert_eq!(battery(&root), (None, "silent"));
        put("BAT0", &[("power_now", "11200000\n")]);
        assert_eq!(battery(&root), (Some(11.2), "ok"));
        // a battery that gives current and voltage instead of power
        std::fs::remove_file(root.join("BAT0/power_now")).unwrap();
        put("BAT0", &[("current_now", "1000000\n"), ("voltage_now", "11500000\n")]);
        assert_eq!(battery(&root), (Some(11.5), "ok"));
        // the cores: no zone, AMD's one-core counter, a readable one, a locked one
        assert_eq!(core_sensor_at(&root, true), "none");
        put("intel-rapl:0:0", &[("name", "core\n"), ("energy_uj", "5\n")]);
        assert_eq!((core_sensor_at(&root, false), core_sensor_at(&root, true)), ("one-core", "ok"));
        std::fs::remove_file(root.join("intel-rapl:0:0/energy_uj")).unwrap();
        std::fs::create_dir_all(root.join("intel-rapl:0:0/energy_uj")).unwrap();
        assert_eq!(core_sensor_at(&root, true), "locked");
        put("intel-rapl:0:0", &[("name", "uncore\n")]);
        assert_eq!(core_sensor_at(&root, true), "none");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[test]
    fn gpus_and_power_are_reported_or_null() {
        let j = usage_json(&[("self", std::process::id())], Duration::from_millis(20));
        assert!(j.contains("\"package_watts\": ") && j.contains("\"core_watts\": ") && j.contains("\"battery_watts\": ") && j.contains("\"package_sensor\": \"") && j.contains("\"core_sensor\": \"") && j.contains("\"battery_sensor\": \"") && j.contains("\"power_source\": ") && j.contains("\"gpus\": ["));
        for g in gpus() {
            assert!(g.card.starts_with("card"));
            if let (Some(u), Some(t)) = (g.vram_used, g.vram_total) {
                assert!(u <= t);
            }
        }
    }

    #[test]
    fn stat_with_spaces_and_parens_in_the_name() {
        // pid (comm) state ppid pgrp session tty tpgid flags minflt cminflt majflt cmajflt utime stime …
        let s = "1234 (a (b) c) S 1 1 1 0 -1 4194560 100 0 0 0 250 50 0 0 20 0 1 0 100 0 0";
        assert_eq!(parse_ticks(s), Some(300));
    }

    #[test]
    fn busy_loop_is_seen_as_cpu() {
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let s2 = stop.clone();
        let h = std::thread::spawn(move || {
            let mut x = 0u64;
            while !s2.load(std::sync::atomic::Ordering::Relaxed) {
                x = std::hint::black_box(x.wrapping_mul(6364136223846793005).wrapping_add(1));
            }
        });
        let pct = cpu_percent(&[std::process::id()], Duration::from_millis(400));
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        h.join().unwrap();
        assert!(pct > 30.0, "a spinning thread should read as busy, got {pct:.1} %");
        let j = usage_json(&[("self", std::process::id())], Duration::from_millis(50));
        assert!(j.contains("\"processes\": [{\"name\": \"self\"") && j.starts_with('{') && j.ends_with('}'));
    }
}
