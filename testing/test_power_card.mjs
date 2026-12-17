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
check("plugged in, the whole computer is not measured", row({ power_source: "mains", battery_percent: 100, battery_watts: null }, m, "whole computer now") === "measured only on battery", null);
check("on battery it is", row({ power_source: "battery", battery_watts: 11.2 }, m, "whole computer now") === "11.2 W", null);
check("an engine before 0.4.91 sends no supply", row({}, m, "power supply") === "not reported", null);
const warm = { records: [rec(), rec({ completion_tokens: 1, finish: "length", energy_j: 5, joules_per_eval_token: 0.1 })] }, w = S.powerOf({}, warm);
check("the console's one-token warm-up is in the sum, never the last answer", w.last.energy_j === 30 && w.count === 1 && w.other === 1 && w.total === 35, w);
check("large sums are in Wh", S.joules(7200) === "2.00 Wh" && S.joules(0.5) === "0.50 J", S.joules(7200));
console.log(bad ? bad + " failed" : "all ok");
process.exit(bad ? 1 : 0);
