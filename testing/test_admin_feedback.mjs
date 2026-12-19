// SPDX-License-Identifier: MIT OR Apache-2.0
// What the console's Admin tab says (sAGI/console/admin.js), its words and its arithmetic: node testing/test_admin_feedback.mjs
import { readFileSync } from "node:fs";
import vm from "node:vm";
const box = {};
vm.runInNewContext(readFileSync(new URL("../sAGI/console/admin.js", import.meta.url), "utf8"), box);
const A = box.BankmlAdmin;
let bad = 0;
const check = (what, ok, seen) => { console.log((ok ? "ok   " : "FAIL ") + what + (ok ? "" : " — " + JSON.stringify(seen))); bad += !ok; };
const row = (rows, k) => rows.find(([n]) => n === k) || [];

check("times are said as people say them", [A.span(42), A.span(185), A.span(7620), A.span(277200 - 3600), A.span(null)].join("|") === "42 s|3 min 05 s|2 h 07 min|3 d 4 h|not measured", A.span(185));

// the restart
check("no restart yet says nothing", A.job({ busy: false, what: "", error: "", done: null, started: null }, 100)[1] === "");
let j = A.job({ busy: true, what: "restarting m.gguf with 3 threads", started: 100 }, 142);
check("a restart in progress says what and for how long", j[0] === "busy" && j[1].startsWith("restarting m.gguf with 3 threads · 42 s so far"), j);
j = A.job({ busy: false, what: "x", error: "2.0 GB cannot hold m.gguf", started: 100 }, 142);
check("a failed restart gives the reason", j[0] === "bad" && j[1] === "failed: 2.0 GB cannot hold m.gguf", j);
j = A.job({ busy: false, what: "x", error: "", done: 163, started: 100 }, 500);
check("a finished restart says when and how long it took", j[0] === "ok" && /^done at \d\d:\d\d:\d\d, in 1 min 03 s: the engine restarted, verified$/.test(j[1]), j);

// the sliders against the running settings
const saved = { threads: 3, ram_gb: 2, gpu_limit: 0.8 };
let p = A.pending({ threads: 3, ram_gb: 2.0, gpu_limit: 0.8 }, saved);
check("unchanged sliders are the running settings", p.changed.length === 0 && p.text.startsWith("these are the settings"), p);
p = A.pending({ threads: 2, ram_gb: 3.5, gpu_limit: 0 }, saved);
check("each change is named, from what to what", p.text === "not applied yet: threads 3 → 2 · RAM 2.0 GB → 3.5 GB · GPU 80 % → off", p.text);
p = A.pending({ threads: 3, ram_gb: 2, gpu_limit: 0.8 }, { threads: 3, ram_gb: null, gpu_limit: 0.8 });
check("a budget never saved is 'not set', not zero", p.text === "not applied yet: RAM not set → 2.0 GB", p.text);
check("settings not read yet are not compared", A.pending({ threads: 1, ram_gb: 1, gpu_limit: 0 }, null).changed.length === 0);

// what a budget buys
check("a budget that fits says the context it buys", A.plan({ ram_gb: 2.5, model: "m.gguf", fits: true, ctx: 2048, kv_gb: 0.3, weights_gb: 1.16, min_ram_gb: 1.5 })[1]
  === "2.5 GB holds m.gguf: weights 1.16 GB, a 2,048-token context (0.3 GB)");
const no = A.plan({ ram_gb: 1, model: "m.gguf", fits: false, ctx: 0, kv_gb: 0, weights_gb: 1.16, min_ram_gb: 1.5 });
check("one that does not fit says the least that does, before Apply", no[0] === "bad" && no[1] === "1.0 GB cannot hold m.gguf: it needs at least 1.5 GB (weights 1.16 GB)", no);
check("without an engine the reason is passed on", A.plan({ ram_gb: 2, error: "no verified engine is running" })[1] === "no verified engine is running");

// Now
const u = { cpu_percent: 187.4, cores: 4, rss_bytes: 1.25e9, mem_available_bytes: 2.1e9, mem_total_bytes: 6.1e9, package_sensor: "ok", gpu_limiter: null };
const m = { completions: 2, prompt_tokens: 64, computed_prompt_tokens: 33, cached_tokens: 31, completion_tokens: 44, records: [],
  since_start: { completions: 300, prompt_tokens: 9000, computed_prompt_tokens: 2500, cached_tokens: 6500, completion_tokens: 12000 } };
const last = { prompt_tokens: 32, cached_tokens: 31, completion_tokens: 4, ttft_ms: 51.2, prompt_tps: 23.3, eval_tps: 19.3 };
let r = A.now(u, m, { hashed_at: 1001 - 7620 }, last, { read: 1000, now: 1001 });
check("the engine row says it answers and when the model was verified", row(r, "engine")[1] === "answering · model verified 2 h 07 min ago" && row(r, "engine")[2] === "ok", row(r, "engine"));
check("tokens read are parted into computed and cached, since the engine started", row(r, "tokens read")[1] === "9,000 · 2,500 computed, 6,500 cached"
  && row(r, "tokens written")[1] === "12,000" && row(r, "answers since the engine started")[1] === "300", row(r, "tokens read"));
check("the last answer's own counts", row(r, "last answer")[1] === "32 read, 31 cached · 4 written", row(r, "last answer"));
check("CPU says what 100 % means", row(r, "CPU")[1] === "187 % of 400 % (4 cores)", row(r, "CPU"));
check("memory and the counter", row(r, "memory available")[1] === "2.10 GB of 6.1" && row(r, "energy counter")[1] === "read" && row(r, "GPU")[1] === "no card in use", r);
r = A.now({ ...u, mem_available_bytes: 0.2e9, package_sensor: "locked", gpu_limiter: { limit: 0.8, allocated_bytes: 256e6 } }, { ...m, since_start: undefined }, null, undefined, { read: 1000, now: 1001 });
check("an engine before 0.4.94 shows the kept answers' sums", row(r, "answers kept")[1] === "2" && row(r, "tokens read")[1] === "64 · 33 computed, 31 cached", r);
check("low memory is marked, a locked counter says how to open it", row(r, "memory available")[2] === "bad" && row(r, "memory available")[1].endsWith("· low")
  && row(r, "energy counter")[1].includes("./install.sh power") && row(r, "GPU")[1] === "80 % limit · 256 MB held", r);
check("an engine that gives no reasons adds no power rows", !r.some(([k]) => k === "its cores' part" || k === "whole computer"), r);
{
  const w = A.now({ ...u, core_sensor: "one-core", battery_sensor: "mains", battery_watts: null }, m, null, last, { read: 1000, now: 1001 });
  check("the cores' part and the whole computer say why they are not measured", row(w, "its cores' part")[1] === "not measured: this AMD processor's counter covers one core alone"
    && row(w, "whole computer")[1].startsWith("not measured: plugged in") && row(w, "whole computer")[2] === "", w);
  const b = A.now({ ...u, core_sensor: "ok", battery_sensor: "ok", battery_watts: 11.24 }, m, null, last, { read: 1000, now: 1001 });
  check("on battery the whole computer's draw is shown", row(b, "whole computer")[1] === "11.2 W from the battery" && row(b, "whole computer")[2] === "ok" && row(b, "its cores' part")[1] === "read", b);
}
check("no answer yet is said, not drawn as zero", row(r, "last answer")[1] === "none yet" && row(r, "first token, last answer")[1] === "not measured" && row(r, "reading · writing")[1] === "not measured", r);
r = A.now(null, null, null, undefined, { read: 1000, now: 1001 });
check("an engine that is not answering has no figures at all", r.length === 2 && row(r, "engine")[2] === "bad" && row(r, "engine")[1].startsWith("not answering") && !r.some(([, v]) => /\b0\b/.test(v)), r);
r = A.now(u, m, null, last, { read: 1000, now: 1042, failed: true });
check("readings the console could not refresh say how old they are", row(r, "read")[2] === "bad" && row(r, "read")[1].includes("42 s ago, the console is not answering"), row(r, "read"));
console.log(bad ? bad + " failed" : "all ok");
process.exit(bad ? 1 : 0);
