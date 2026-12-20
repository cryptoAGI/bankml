// SPDX-License-Identifier: MIT OR Apache-2.0
//! Per-completion measurements: one `Record` per completion, taken in `Native::complete_with`, kept in a bounded
//! ring and served at `GET /bankml/metrics`. Rates follow llama-bench's definitions (`pp`, `tg`) so they compare
//! with llama.cpp. Unmeasured fields are `null`, never estimated.
//! Details: docs/modules/metrics.md.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

/// Ring capacity; the oldest record is dropped first.
pub const KEEP: usize = 256;

/// One completion, as the engine measured it.
#[derive(Debug, Clone, Default)]
pub struct Record {
    /// End of the completion, in Unix seconds.
    pub at: f64,
    pub model: String,
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    /// Milliseconds: uncached prompt computation (`prompt_ms`), time to the first generated token (`ttft_ms`),
    /// generation after it (`eval_ms`).
    pub prompt_ms: f64,
    pub ttft_ms: Option<f64>,
    pub eval_ms: f64,
    pub finish: String,
    pub grammar_ms: f64,
    pub resampled: usize,
    /// CPU package energy over the completion (an integrated GPU included); `None` without RAPL.
    pub energy_j: Option<f64>,
    /// The same energy in its two parts: reading the uncached prompt, and generating.
    pub prompt_j: Option<f64>,
    pub eval_j: Option<f64>,
    /// The CPU cores' part of `energy_j`; the rest is the integrated GPU, the memory controller and the fabric.
    pub core_j: Option<f64>,
    /// The part of the prompt's 1-bit weight products a card computed, 0 to 1; `None` when no card works here or no
    /// prompt token was computed. 0 where the card's kernel takes one token at a time (Vulkan): the CPU reads prompts.
    pub gpu_prompt_share: Option<f64>,
    /// The part of the generation's 1-bit weight products a card computed, 0 to 1; `None` when no card works here.
    /// The prompt is left out: `gpu_prompt_share` is its own.
    pub gpu_share: Option<f64>,
    /// Milliseconds of the generation a card had work in hand: from the submit until the CPU, its own rows done,
    /// collected the result. An upper bound on the card's computing time.
    pub gpu_ms: Option<f64>,
    /// The 1-bit kernel: `lookup` (weights held twice) or `rows`; `None` for another weight type.
    pub kernel: Option<&'static str>,
}

/// Running totals of the 1-bit products: weights multiplied, the card's part of them, the card's time in ns.
static WORK: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

/// Counts a product of `all` weights, `card` of them computed by a card.
pub fn count_product(all: usize, card: usize) {
    WORK[0].fetch_add(all as u64, Ordering::Relaxed);
    WORK[1].fetch_add(card as u64, Ordering::Relaxed);
}

/// Counts time a card had work in hand.
pub fn count_card_time(d: std::time::Duration) {
    WORK[2].fetch_add(d.as_nanos() as u64, Ordering::Relaxed);
}

/// The totals so far; [`Work::until`] is what happened between two of them.
#[derive(Debug, Clone, Copy)]
pub struct Work([u64; 3]);

impl Work {
    pub fn now() -> Self {
        Work(std::array::from_fn(|i| WORK[i].load(Ordering::Relaxed)))
    }

    /// (the card's share of the weights multiplied, its milliseconds); no share when nothing was counted.
    pub fn until(&self, end: &Work) -> (Option<f64>, f64) {
        let d: [u64; 3] = std::array::from_fn(|i| end.0[i] - self.0[i]);
        ((d[0] > 0).then(|| d[1] as f64 / d[0] as f64), d[2] as f64 / 1e6)
    }
}

impl Record {
    /// Prompt tokens per second over the uncached part (`pp`).
    pub fn prompt_tps(&self) -> Option<f64> {
        let n = self.prompt_tokens.saturating_sub(self.cached_tokens);
        (self.prompt_ms > 0.0 && n > 0).then(|| n as f64 / (self.prompt_ms / 1e3))
    }

    /// Generated tokens per second (`tg`).
    pub fn eval_tps(&self) -> Option<f64> {
        (self.eval_ms > 0.0 && self.completion_tokens > 0).then(|| self.completion_tokens as f64 / (self.eval_ms / 1e3))
    }

    pub fn joules_per_token(&self) -> Option<f64> {
        self.energy_j.filter(|_| self.completion_tokens > 0).map(|e| e / self.completion_tokens as f64)
    }

    /// Joules for each prompt token computed (a cached one costs nothing).
    pub fn joules_per_prompt_token(&self) -> Option<f64> {
        let n = self.prompt_tokens.saturating_sub(self.cached_tokens);
        self.prompt_j.filter(|_| n > 0).map(|e| e / n as f64)
    }

    /// Joules for each generated token, the prompt's energy left out (`joules_per_token` charges it to the answer).
    pub fn joules_per_eval_token(&self) -> Option<f64> {
        self.eval_j.filter(|_| self.completion_tokens > 0).map(|e| e / self.completion_tokens as f64)
    }

    pub fn json(&self) -> String {
        let f = |v: Option<f64>, d: usize| v.map(|x| format!("{x:.d$}")).unwrap_or_else(|| "null".into());
        format!("{{\"at\": {:.3}, \"model\": {}, \"prompt_tokens\": {}, \"cached_tokens\": {}, \"completion_tokens\": {}, \"prompt_ms\": {:.1}, \
                 \"ttft_ms\": {}, \"eval_ms\": {:.1}, \"prompt_tps\": {}, \"eval_tps\": {}, \"finish\": {}, \"grammar_ms\": {:.1}, \"resampled\": {}, \
                 \"energy_j\": {}, \"joules_per_token\": {}, \"prompt_j\": {}, \"eval_j\": {}, \"core_j\": {}, \
                 \"joules_per_prompt_token\": {}, \"joules_per_eval_token\": {}, \"gpu_prompt_share\": {}, \"gpu_share\": {}, \"gpu_ms\": {}, \"kernel\": {}}}",
                self.at, crate::gguf::jstr(&self.model), self.prompt_tokens, self.cached_tokens, self.completion_tokens, self.prompt_ms,
                f(self.ttft_ms, 1), self.eval_ms, f(self.prompt_tps(), 2), f(self.eval_tps(), 2), crate::gguf::jstr(&self.finish),
                self.grammar_ms, self.resampled, f(self.energy_j, 3), f(self.joules_per_token(), 4),
                f(self.prompt_j, 3), f(self.eval_j, 3), f(self.core_j, 3), f(self.joules_per_prompt_token(), 4), f(self.joules_per_eval_token(), 4),
                f(self.gpu_prompt_share, 4), f(self.gpu_share, 4), f(self.gpu_ms, 1), self.kernel.map(crate::gguf::jstr).unwrap_or_else(|| "null".into()))
    }
}

static RING: Mutex<VecDeque<Record>> = Mutex::new(VecDeque::new());

/// Sums over every completion since the engine started. The ring forgets past `KEEP`; these do not.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Totals {
    pub completions: u64,
    pub prompt_tokens: u64,
    /// Of `prompt_tokens`, those the slot already held: nothing was computed for them.
    pub cached_tokens: u64,
    pub completion_tokens: u64,
    /// Energy of the completions that were measured, how many they were, and the tokens they generated.
    pub energy_j: f64,
    pub measured: u64,
    pub measured_completion_tokens: u64,
}

impl Totals {
    fn add(&mut self, r: &Record) {
        self.completions += 1;
        self.prompt_tokens += r.prompt_tokens as u64;
        self.cached_tokens += r.cached_tokens.min(r.prompt_tokens) as u64;
        self.completion_tokens += r.completion_tokens as u64;
        if let Some(e) = r.energy_j {
            self.energy_j += e;
            self.measured += 1;
            self.measured_completion_tokens += r.completion_tokens as u64;
        }
    }

    pub fn json(&self) -> String {
        let e = (self.measured > 0).then_some(self.energy_j);
        let jpt = e.filter(|_| self.measured_completion_tokens > 0).map(|e| e / self.measured_completion_tokens as f64);
        let f = |v: Option<f64>, d: usize| v.map(|x| format!("{x:.d$}")).unwrap_or_else(|| "null".into());
        format!("{{\"completions\": {}, \"prompt_tokens\": {}, \"computed_prompt_tokens\": {}, \"cached_tokens\": {}, \"completion_tokens\": {}, \
                 \"energy_j\": {}, \"measured\": {}, \"joules_per_token\": {}}}",
                self.completions, self.prompt_tokens, self.prompt_tokens - self.cached_tokens, self.cached_tokens, self.completion_tokens,
                f(e, 3), self.measured, f(jpt, 4))
    }
}

static TOTALS: Mutex<Totals> = Mutex::new(Totals { completions: 0, prompt_tokens: 0, cached_tokens: 0, completion_tokens: 0, energy_j: 0.0, measured: 0,
                                                   measured_completion_tokens: 0 });

/// The sums since the engine started.
pub fn totals() -> Totals {
    *TOTALS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Appends a record, dropping the oldest past `KEEP`; the sums since the start keep it.
pub fn push(r: Record) {
    TOTALS.lock().unwrap_or_else(|e| e.into_inner()).add(&r);
    let mut q = RING.lock().unwrap_or_else(|e| e.into_inner());
    if q.len() == KEEP {
        q.pop_front();
    }
    q.push_back(r);
}

/// The records, oldest first.
pub fn records() -> Vec<Record> {
    RING.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
}

/// Body of `GET /bankml/metrics`: the records kept and their totals, and `since_start`, the same sums over every
/// completion since the engine started. `prompt_tokens` counts what was sent; `computed_prompt_tokens` and
/// `cached_tokens` are its two parts. Energy totals cover measured records only.
pub fn json() -> String {
    let rs = records();
    let cached: usize = rs.iter().map(|r| r.cached_tokens.min(r.prompt_tokens)).sum();
    let tin: usize = rs.iter().map(|r| r.prompt_tokens).sum();
    let tout: usize = rs.iter().map(|r| r.completion_tokens).sum();
    let measured: Vec<&Record> = rs.iter().filter(|r| r.energy_j.is_some()).collect();
    let energy = (!measured.is_empty()).then(|| measured.iter().filter_map(|r| r.energy_j).sum::<f64>());
    let energy_out: usize = measured.iter().map(|r| r.completion_tokens).sum();
    let jpt = energy.filter(|_| energy_out > 0).map(|e| e / energy_out as f64);
    let f = |v: Option<f64>, d: usize| v.map(|x| format!("{x:.d$}")).unwrap_or_else(|| "null".into());
    format!("{{\"source\": \"bankml metrics.rs (measured in the engine)\", \"kept\": {}, \"keep\": {KEEP}, \"prompt_tokens\": {tin}, \
             \"computed_prompt_tokens\": {}, \"cached_tokens\": {cached}, \"completion_tokens\": {tout}, \"energy_j\": {}, \"joules_per_token\": {}, \
             \"since_start\": {}, \"records\": [{}]}}",
            rs.len(), tin - cached, f(energy, 3), f(jpt, 4), totals().json(), rs.iter().map(Record::json).collect::<Vec<_>>().join(", "))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rates_and_energy_are_measured_or_null() {
        let r = Record { prompt_tokens: 120, cached_tokens: 20, completion_tokens: 50, prompt_ms: 500.0, eval_ms: 2500.0,
                         energy_j: Some(10.0), ..Default::default() };
        assert_eq!(r.prompt_tps(), Some(200.0));
        assert_eq!(r.eval_tps(), Some(20.0));
        assert_eq!(r.joules_per_token(), Some(0.2));
        let none = Record { completion_tokens: 0, ..r.clone() };
        assert_eq!((none.eval_tps(), none.joules_per_token()), (None, None));
        let split = Record { prompt_j: Some(4.0), eval_j: Some(6.0), ..r.clone() };
        assert_eq!((split.joules_per_prompt_token(), split.joules_per_eval_token()), (Some(0.04), Some(0.12)));
        assert_eq!((r.joules_per_prompt_token(), r.joules_per_eval_token()), (None, None));
        let unmeasured = Record { energy_j: None, ..r };
        assert!(unmeasured.json().contains("\"energy_j\": null, \"joules_per_token\": null"));
    }

    #[test]
    fn the_card_is_credited_with_its_rows_only() {
        assert_eq!(Work([10, 0, 5]).until(&Work([110, 25, 2_000_005])), (Some(0.25), 2.0));
        assert_eq!(Work([10, 0, 5]).until(&Work([10, 0, 5])), (None, 0.0));
        let r = Record { gpu_share: Some(0.25), gpu_ms: Some(2.0), kernel: Some("lookup"), ..Default::default() };
        assert!(r.json().ends_with("\"gpu_share\": 0.2500, \"gpu_ms\": 2.0, \"kernel\": \"lookup\"}"));
        assert!(Record::default().json().ends_with("\"gpu_share\": null, \"gpu_ms\": null, \"kernel\": null}"));
    }

    #[test]
    fn the_ring_keeps_the_last_ones() {
        for i in 0..KEEP + 3 {
            push(Record { completion_tokens: i, ..Default::default() });
        }
        let rs = records();
        assert_eq!(rs.len(), KEEP);
        assert_eq!(rs.last().unwrap().completion_tokens, KEEP + 2);
        assert!(json().starts_with('{') && json().contains(&format!("\"kept\": {KEEP}")));
        // the ring forgot three; the sums since the start did not (other tests push too, so at least)
        assert!(totals().completions >= (KEEP + 3) as u64 && json().contains("\"since_start\": {\"completions\": "));
    }

    #[test]
    fn the_totals_part_the_prompt_into_computed_and_cached() {
        let mut t = Totals::default();
        t.add(&Record { prompt_tokens: 100, cached_tokens: 0, completion_tokens: 10, energy_j: Some(5.0), ..Default::default() });
        t.add(&Record { prompt_tokens: 100, cached_tokens: 99, completion_tokens: 30, energy_j: None, ..Default::default() });
        assert_eq!((t.completions, t.prompt_tokens, t.cached_tokens, t.completion_tokens, t.measured, t.measured_completion_tokens), (2, 200, 99, 40, 1, 10));
        assert!(t.json().contains("\"computed_prompt_tokens\": 101, \"cached_tokens\": 99") && t.json().ends_with("\"joules_per_token\": 0.5000}"));
        assert!(Totals::default().json().contains("\"energy_j\": null") && Totals::default().json().ends_with("\"joules_per_token\": null}"));
    }
}
