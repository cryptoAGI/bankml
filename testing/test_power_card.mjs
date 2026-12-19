// SPDX-License-Identifier: MIT OR Apache-2.0
// The power card of bankML/status.js, its arithmetic and its words: node testing/test_power_card.mjs
import { readFileSync } from "node:fs";
import vm from "node:vm";
const box = {};
vm.runInNewContext(readFileSync(new URL("../bankML/status.js", import.meta.url), "utf8"), box);
const S = box.BankmlStatus;
let bad = 0;
const check = (what, ok, seen) => { console.log((ok ? "ok   " : "FAIL ") + what + (ok ? "" : " — " + JSON.stringify(seen))); bad += !ok; };
const rec = (o) => ({ model: "a", energy_j: 30, prompt_j: 10, eval_j: 20, prompt_ms: 2000, eval_ms: 5000, joules_per_prompt_token: 0.5, joules_per_eval_token: 2, ...o });
const row = (u, m, k) => (S.powerRows(u, m).find(([n]) => n === k) || [])[1];

const m = { records: [rec(), rec({ joules_per_eval_token: 4 }), rec(), rec({ model: "b", joules_per_eval_token: 99 }), rec({ energy_j: null }), rec({ joules_per_eval_token: 1.5 })] };
const p = S.powerOf({}, m);
check("watts are joules over seconds, each part apart", p.readWatts === 5 && p.writeWatts === 4, p);
check("the usual is the median of earlier answers of the same model", p.usual === 2 && p.change === -0.25, [p.usual, p.change]);
check("an answer without energy is not counted", p.count === 5 && p.total === 150, [p.count, p.total]);
check("the comparison in words", row({}, m, "against the usual") === "25 % less per token written (median 2.00 J)", row({}, m, "against the usual"));
check("tokens per Wh", row({}, m, "tokens written per Wh") === "2,400", row({}, m, "tokens written per Wh"));
check("reading and writing carry J, W and J per token", row({}, m, "reading the prompt") === "10.0 J at 5.0 W · 0.50 J per token", row({}, m, "reading the prompt"));
check("nothing measured is said, not drawn as zero", row({}, {}, "last answer") === "not measured" && row({}, {}, "processor chip now") === "not measured" && row({}, {}, "all 0 answers measured") === "none yet", S.powerRows({}, {}));
check("two earlier answers are too few to compare", row({}, { records: [rec(), rec(), rec()] }, "against the usual").startsWith("needs 3"), null);
const MAINS = "not measured: plugged in, the battery measures nothing (unplug to measure)";
check("plugged in, the whole computer is not measured, and why", row({ power_source: "mains", battery_percent: 100, battery_watts: null }, m, "whole computer now") === MAINS
  && row({ battery_sensor: "mains", battery_watts: null }, m, "whole computer now") === MAINS, row({ battery_sensor: "mains" }, m, "whole computer now"));
check("no battery, and a battery that says nothing, are told apart", row({ battery_sensor: "none" }, m, "whole computer now") === "not measured: this computer has no battery"
  && row({ battery_sensor: "silent", power_source: "battery" }, m, "whole computer now") === "not measured: the battery reports neither power nor current", null);
check("the cores' part says why it is missing", row({ core_sensor: "one-core", core_watts: null }, m, "of it, the CPU cores") === "not measured: this AMD processor's counter covers one core alone"
  && row({ core_sensor: "none" }, m, "of it, the CPU cores") === "not measured: this processor has no counter for its cores", row({ core_sensor: "one-core" }, m, "of it, the CPU cores"));
check("the cores' part, measured", row({ core_sensor: "ok", core_watts: 3.21 }, m, "of it, the CPU cores") === "3.2 W", null);
check("an engine that gives no reason for the cores shows no row", !S.powerRows({}, m).some(([k]) => k === "of it, the CPU cores"), null);
check("on battery it is", row({ power_source: "battery", battery_watts: 11.2 }, m, "whole computer now") === "11.2 W", null);
check("an engine before 0.4.91 sends no supply", row({}, m, "power supply") === "not reported", null);
const warm = { records: [rec(), rec({ completion_tokens: 1, finish: "length", energy_j: 5, joules_per_eval_token: 0.1 })] }, w = S.powerOf({}, warm);
check("the console's one-token warm-up is in the sum, never the last answer", w.last.energy_j === 30 && w.count === 1 && w.other === 1 && w.total === 35, w);
check("large sums are in Wh", S.joules(7200) === "2.00 Wh" && S.joules(0.5) === "0.50 J", S.joules(7200));
// the engine's own sums since it started (after 0.4.93)
const since = { completions: 300, prompt_tokens: 9000, computed_prompt_tokens: 2500, cached_tokens: 6500, completion_tokens: 12000, energy_j: 9000, measured: 280, joules_per_token: 0.8 };
check("an engine without since_start adds no row", row({}, m, "since the engine started") === undefined, S.powerRows({}, m).length);
check("the energy since the engine started, past the answers kept", row({}, { ...m, since_start: since }, "since the engine started") === "2.50 Wh over 280 measured · 0.80 J per token written, reading included", row({}, { ...m, since_start: since }, "since the engine started"));
check("nothing measured since the start is said", row({}, { ...m, since_start: { ...since, energy_j: null, measured: 0, joules_per_token: null } }, "since the engine started") === "none measured yet", null);
const ar = (mm, k) => (S.answerRows(mm).find(([n]) => n === k) || [])[1];
const mm = { records: [rec(), rec()], keep: 256, prompt_tokens: 64, completion_tokens: 44, since_start: since };
check("answers: counted since the engine started, the prompt parted into computed and cached", ar(mm, "requests since the engine started") === "300" && ar(mm, "of them kept (at most 256)") === "2"
  && ar(mm, "tokens read") === "9,000 · 2,500 computed, 6,500 cached" && ar(mm, "tokens written") === "12,000", S.answerRows(mm));
check("answers: an older engine shows the kept sums, as before", ar({ records: [rec()], prompt_tokens: 64, completion_tokens: 44 }, "answers") === "1" && ar({ records: [rec()], prompt_tokens: 64, completion_tokens: 44 }, "tokens read") === "64", null);
check("answers: no metrics is not zero", ar({}, "tokens read") === "not measured" && ar({}, "last: prompt") === "not measured", S.answerRows({}));
console.log(bad ? bad + " failed" : "all ok");
process.exit(bad ? 1 : 0);
