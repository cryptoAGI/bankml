// SPDX-License-Identifier: MIT OR Apache-2.0
//! Tokenizer: GGUF `gpt2`-model byte-level BPE with the `qwen2` (Qwen3, Bonsai) and `smollm` (SmolLM2, mindX's
//! `mindx-genN`) pre-tokenizers, token-identical to llama.cpp b11192's `llama_tokenize` (llama-vocab.cpp,
//! unicode.cpp):
//!
//! 1. Special tokens are cut out first, longest first: CONTROL (3) and USER_DEFINED (4) ones, or only USER_DEFINED
//!    ones without `parse_special` (`tokenizer_st_partition`).
//! 2. Each remaining span is pre-tokenized: `qwen2` by Qwen2's pattern (`pretokenize`), `smollm` by a digit pass
//!    followed by GPT-2's pattern (`pretokenize_smollm`).
//! 3. Each piece's UTF-8 bytes become GPT-2's printable byte characters, one token each; the adjacent pair with the
//!    lowest merge rank is merged (the leftmost on ties) until none is left.
//!
//! Details: docs/modules/tokenizer.md.

use crate::gguf::Mmap;
use crate::unicode_letters::is_letter;
use std::collections::{BinaryHeap, HashMap};
use std::cmp::Reverse;
use std::hash::{BuildHasherDefault, Hasher};
use std::path::Path;
use std::sync::Mutex;

/// A multiplicative hash for the merge table's packed `(left, right)` keys: one multiply instead of SipHash's rounds.
/// The keys are token ids from the model file, not from the person typing, so flooding is not a concern here.
#[derive(Default)]
struct PairHash(u64);

impl Hasher for PairHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ b as u64).wrapping_mul(0x51_7c_c1_b7_27_22_0a_95);
        }
    }
    fn write_u64(&mut self, k: u64) {
        self.0 = (k ^ (k >> 29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }
}

type PairMap = HashMap<u64, (u32, u32), BuildHasherDefault<PairHash>>;

/// Pieces already merged, `piece -> ids`: text repeats its words, so most pieces are found here (tokenizers 1.0 keeps
/// a word cache of 65,536 too). BPE is a function of the piece alone, so a hit gives the ids the merge would.
type WordCache = HashMap<Box<str>, Box<[u32]>, BuildHasherDefault<PairHash>>;
const WORD_CACHE: usize = 1 << 16;

fn pair(a: u32, b: u32) -> u64 {
    (a as u64) << 32 | b as u64
}

/// Pieces up to this many bytes merge by rescanning their pairs; longer ones through a priority queue. tokenizers
/// 1.0 draws the same line (at 24 bytes): the rescan is quicker for short words, the queue for long runs.
const SHORT_PIECE: usize = 24;

/// The pre-tokenizers this module reproduces (`tokenizer.ggml.pre`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Pre {
    /// `qwen2`: Qwen3, Bonsai.
    Qwen2,
    /// `smollm`: SmolLM2 and mindX's lineage built on it.
    Smollm,
}

/// Whether a header's vocabulary is one this module reproduces (byte-level BPE with a known pre-tokenizer).
pub fn check_gguf(h: &crate::gguf::Header) -> Result<(), String> {
    let s = |k: &str| match h.kv.get(k) {
        Some(crate::gguf::Val::S(v)) => v.clone(),
        _ => String::new(),
    };
    pre_of(&s("tokenizer.ggml.model"), &s("tokenizer.ggml.pre")).map(|_| ())
}

fn pre_of(model: &str, pre: &str) -> Result<Pre, String> {
    match (model, pre) {
        ("gpt2", "qwen2") => Ok(Pre::Qwen2),
        ("gpt2", "smollm") => Ok(Pre::Smollm),
        _ => Err(format!("tokenizer {model:?}/{pre:?}: the tokenizers reproduced are gpt2/qwen2 (Qwen3, Bonsai) and gpt2/smollm (SmolLM2)")),
    }
}

/// A byte-level BPE vocabulary with llama.cpp's token types, merges and special tokens.
pub struct Tokenizer {
    pub tokens: Vec<String>,
    pub pre: Pre,
    types: Vec<i32>,
    ids: HashMap<String, u32>,
    /// `pair(left id, right id) -> (rank, merged id)`.
    merges: PairMap,
    /// Each byte's token, or `NO_TOKEN` when the vocabulary has none (SmolLM2 lacks 21).
    byte_id: [u32; 256],
    /// `(text, id, type)`, longest first.
    specials: Vec<(String, u32, i32)>,
    /// For each byte, the indices into `specials` of those that start with it: one pass over the text finds which
    /// special tokens occur at all, and only those are cut out.
    special_by_byte: Vec<Vec<u16>>,
    /// Emptied when full; shared by every thread using the tokenizer.
    cache: Mutex<WordCache>,
}

const CONTROL: i32 = 3;

/// llama-vocab.cpp b11192's end-of-generation names: each one in the vocabulary ends generation, and is made a
/// CONTROL token if the file says otherwise ("control-looking token … its type will be overridden").
const EOG_NAMES: [&str; 22] = ["<|eot_id|>", "<|im_end|>", "<|end|>", "<|return|>", "<|call|>", "<|flush|>", "<|calls|>", "<end_of_turn>",
    "<|endoftext|>", "</s>", "<|eom_id|>", "<EOT>", "_<EOT>", "[EOT]", "[EOS]", "<|end_of_text|>", "<end_of_utterance>", "<eos>",
    "<turn|>", "<|tool_response>", "<｜end▁of▁sentence｜>", "[e~["];

/// llama-vocab.cpp b11192's fill-in-the-middle names, by role (prefix, suffix, middle, pad, repo, file separator): the
/// one found becomes a CONTROL token; pad, repo and separator also end generation.
const FIM_NAMES: [&[&str]; 6] = [
    &["<|fim_prefix|>", "<fim-prefix>", "<fim_prefix>", "<｜fim▁begin｜>", "<PRE>", "▁<PRE>", "<|code_prefix|>", "<|prefix|>"],
    &["<|fim_suffix|>", "<fim-suffix>", "<fim_suffix>", "<｜fim▁hole｜>", "<SUF>", "▁<SUF>", "<|code_suffix|>", "<|suffix|>"],
    &["<|fim_middle|>", "<fim-middle>", "<fim_middle>", "<｜fim▁end｜>", "<MID>", "▁<MID>", "<|code_middle|>", "<|middle|>"],
    &["<|fim_pad|>", "<fim-pad>", "<fim_pad>", "<PAD>", "[PAD]"],
    &["<|fim_repo|>", "<|repo_name|>", "<fim-repo>", "<REPO>", "<reponame>"],
    &["<|file_sep|>"],
];

/// The token types llama.cpp actually uses: llama-vocab.cpp b11192 overrides the file's by text after loading. Every
/// end-of-generation name and the fill-in-the-middle token of each role become CONTROL (so `</s>` in the Qwen3
/// vocabulary, NORMAL in the file, is parsed as a special token and renders as nothing); gpt-oss's four channel
/// markers become USER_DEFINED. A role with two candidates is found in hash-map order there, so such a vocabulary is
/// refused rather than guessed.
fn llama_vocab_types(tokens: &[String], types: &mut [i32]) -> Result<(), String> {
    let ids: HashMap<&str, usize> = tokens.iter().enumerate().map(|(i, t)| (t.as_str(), i)).collect();
    for names in FIM_NAMES {
        let found: Vec<usize> = names.iter().filter_map(|n| ids.get(n).copied()).collect();
        if found.len() > 1 && found.iter().any(|&i| types[i] != CONTROL) {
            return Err(format!("the vocabulary has {} candidates for one fill-in-the-middle role ({}); llama.cpp picks one in hash order: not reproduced",
                               found.len(), found.iter().map(|&i| tokens[i].as_str()).collect::<Vec<_>>().join(", ")));
        }
        for i in found {
            types[i] = CONTROL;
        }
    }
    for n in EOG_NAMES {
        if let Some(&i) = ids.get(n) {
            types[i] = CONTROL;
        }
    }
    for n in ["<|channel|>", "<|message|>", "<|start|>", "<|constrain|>"] {
        if let Some(&i) = ids.get(n) {
            types[i] = USER_DEFINED;
        }
    }
    Ok(())
}
/// A byte the vocabulary has no token for.
const NO_TOKEN: u32 = u32::MAX;
const USER_DEFINED: i32 = 4;

/// GPT-2's map from each byte to a printable character (`bytes_to_unicode`).
fn byte_chars() -> [char; 256] {
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        out[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

// ---------------------------------------------------------------- reading the vocabulary from GGUF ----------

struct Rd<'a> {
    b: &'a [u8],
    o: usize,
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.o.checked_add(n).filter(|&e| e <= self.b.len()).ok_or("GGUF header truncated")?;
        let s = &self.b[self.o..end];
        self.o = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self) -> Result<usize, String> {
        let n = self.u64()?;
        usize::try_from(n).ok().filter(|&n| n <= self.b.len()).ok_or_else(|| format!("GGUF length {n} exceeds the file"))
    }
    fn str(&mut self) -> Result<String, String> {
        let n = self.len()?;
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn skip(&mut self, t: u32, depth: u32) -> Result<(), String> {
        match t {
            0 | 1 | 7 => self.take(1).map(|_| ()),
            2 | 3 => self.take(2).map(|_| ()),
            4..=6 => self.take(4).map(|_| ()),
            10..=12 => self.take(8).map(|_| ()),
            8 => self.str().map(|_| ()),
            9 if depth < 4 => {
                let (et, n) = (self.u32()?, self.len()?);
                for _ in 0..n {
                    self.skip(et, depth + 1)?;
                }
                Ok(())
            }
            _ => Err(format!("unsupported GGUF value type {t}")),
        }
    }
}

impl Tokenizer {
    /// The vocabulary of a GGUF file (`tokenizer.ggml.{model,pre,tokens,token_type,merges}`); refused unless it is
    /// the `gpt2` model with a pre-tokenizer this module reproduces (`qwen2` or `smollm`).
    pub fn from_gguf(path: &Path) -> Result<Self, String> {
        let mm = Mmap::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut r = Rd { b: mm.bytes(), o: 0 };
        if r.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let (_version, _nt, nkv) = (r.u32()?, r.u64()?, r.u64()?);
        let (mut model, mut pre) = (String::new(), String::new());
        let (mut tokens, mut types, mut merges) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..nkv {
            let k = r.str()?;
            let t = r.u32()?;
            match (k.as_str(), t) {
                ("tokenizer.ggml.model", 8) => model = r.str()?,
                ("tokenizer.ggml.pre", 8) => pre = r.str()?,
                (k, _) if k.starts_with("tokenizer.ggml.fim_") => {
                    return Err(format!("{k} in the header: llama.cpp then skips its detection by text for that role; not reproduced"))
                }
                ("tokenizer.ggml.tokens" | "tokenizer.ggml.merges", 9) => {
                    let (et, n) = (r.u32()?, r.len()?);
                    if et != 8 {
                        return Err(format!("{k}: expected strings, found type {et}"));
                    }
                    let v = if k.ends_with("tokens") { &mut tokens } else { &mut merges };
                    for _ in 0..n {
                        v.push(r.str()?);
                    }
                }
                ("tokenizer.ggml.token_type", 9) => {
                    let (et, n) = (r.u32()?, r.len()?);
                    if et != 5 {
                        return Err(format!("{k}: expected i32, found type {et}"));
                    }
                    for _ in 0..n {
                        types.push(r.u32()? as i32);
                    }
                }
                _ => r.skip(t, 0)?,
            }
        }
        let pre = pre_of(&model, &pre)?;
        let mut t = Self::new(tokens, types, &merges)?;
        t.pre = pre;
        Ok(t)
    }

    pub fn new(tokens: Vec<String>, mut types: Vec<i32>, merges: &[String]) -> Result<Self, String> {
        if types.len() != tokens.len() {
            return Err("token_type and tokens differ in length".into());
        }
        llama_vocab_types(&tokens, &mut types)?;
        let ids: HashMap<String, u32> = tokens.iter().enumerate().map(|(i, t)| (t.clone(), i as u32)).collect();
        let mut byte_id = [NO_TOKEN; 256];
        for (b, c) in byte_chars().iter().enumerate() {
            byte_id[b] = ids.get(&c.to_string()).copied().unwrap_or(NO_TOKEN);
        }
        let mut mm = PairMap::with_capacity_and_hasher(merges.len(), Default::default());
        for (rank, m) in merges.iter().enumerate() {
            let (a, b) = m.split_once(' ').ok_or_else(|| format!("merge {rank} has no space: {m:?}"))?;
            match (ids.get(a), ids.get(b), ids.get(&format!("{a}{b}"))) {
                (Some(&ia), Some(&ib), Some(&im)) => {
                    mm.entry(pair(ia, ib)).or_insert((rank as u32, im));
                }
                // llama.cpp merges by text, so a merge naming a string outside the vocabulary still applies there;
                // merging by id here would differ, so such a vocabulary is refused (none of the pinned ones has one).
                _ => return Err(format!("merge {rank} ({m:?}) names a string outside the vocabulary: not reproduced")),
            }
        }
        let mut specials: Vec<(String, u32, i32)> = tokens
            .iter()
            .zip(&types)
            .enumerate()
            .filter(|(_, (_, &ty))| ty == CONTROL || ty == USER_DEFINED)
            .map(|(i, (t, &ty))| (t.clone(), i as u32, ty))
            .collect();
        specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then(a.1.cmp(&b.1)));
        let mut special_by_byte = vec![Vec::new(); 256];
        for (k, (s, _, _)) in specials.iter().enumerate() {
            if let Some(&b) = s.as_bytes().first() {
                special_by_byte[b as usize].push(u16::try_from(k).map_err(|_| "more than 65,536 special tokens")?);
            }
        }
        let cache = Mutex::new(WordCache::default());
        Ok(Tokenizer { tokens, pre: Pre::Qwen2, types, ids, merges: mm, byte_id, specials, special_by_byte, cache })
    }

    /// A token's bytes, as llama.cpp's detokenizer gives them without special tokens: a normal token's GPT-2
    /// characters mapped back to bytes, a user-defined token's text as written, a control token nothing.
    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        match self.types.get(id as usize) {
            Some(3) => Vec::new(),
            Some(4) => t.as_bytes().to_vec(),
            _ => {
                let chars = byte_chars();
                t.chars().map(|c| chars.iter().position(|&b| b == c).map(|b| b as u8).unwrap_or(b'?')).collect()
            }
        }
    }

    /// A token's piece as llama.cpp's `token_to_piece(…, special = true)` gives it, the bytes its grammar matches:
    /// control, user-defined and unknown tokens as written; a normal token's GPT-2 characters mapped back to bytes
    /// (`llama_decode_text`, with its `[UNK_BYTE_0x…]` for a character outside the map); anything else nothing.
    pub fn piece(&self, id: u32) -> Vec<u8> {
        let Some(t) = self.tokens.get(id as usize) else { return Vec::new() };
        match self.types.get(id as usize) {
            Some(2..=4) => t.as_bytes().to_vec(),
            Some(1) => {
                let chars = byte_chars();
                let mut out = Vec::with_capacity(t.len());
                for c in t.chars() {
                    match chars.iter().position(|&b| b == c) {
                        Some(b) => out.push(b as u8),
                        None => {
                            let mut u = [0u8; 4];
                            out.extend(b"[UNK_BYTE_0x");
                            for b in c.encode_utf8(&mut u).bytes() {
                                out.extend(format!("{b:02x}").bytes());
                            }
                            out.extend(t.bytes());
                            out.push(b']');
                        }
                    }
                }
                out
            }
            _ => Vec::new(),
        }
    }

    /// The tokens that end generation, as llama-vocab.cpp b11192 collects them: the FIM pad / repo / file-separator
    /// tokens, every token named in its end-of-turn list, and the GGUF's own eos / eot / eom ids.
    pub fn eog_ids(&self, kv_ids: &[u32]) -> Vec<u32> {
        let mut out: Vec<u32> = FIM_NAMES[3..].iter().filter_map(|names| names.iter().find_map(|n| self.id(n))).collect();
        out.extend(EOG_NAMES.iter().filter_map(|n| self.id(n)));
        out.extend(kv_ids.iter().copied().filter(|&i| (i as usize) < self.tokens.len()));
        let text = |i: &u32| self.tokens[*i as usize].as_str();
        // b11192's two exceptions: <|end|> is not an end when <|return|> and <|call|> (or <|calls|>, <|flush|>) are;
        // </s> is not when <|tool_response> is.
        let has = |out: &[u32], s: &str| out.iter().any(|i| text(i) == s);
        let call = has(&out, "<|call|>") || has(&out, "<|calls|>");
        if call && has(&out, "<|end|>") && (has(&out, "<|return|>") || has(&out, "<|flush|>")) {
            out.retain(|i| text(i) != "<|end|>");
        }
        if has(&out, "<|tool_response>") && has(&out, "</s>") {
            out.retain(|i| text(i) != "</s>");
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// Token ids of `text`, as llama.cpp's `llama_tokenize(…, add_special = false, parse_special)`.
    pub fn encode(&self, text: &str, parse_special: bool) -> Vec<u32> {
        // 1. cut out special tokens, longest first, from the spans that are still raw text
        let mut parts: Vec<Result<u32, &str>> = vec![Err(text)];
        // a special token absent from the whole text is absent from every span of it, so only those present are
        // searched for, in the same longest-first order
        let mut present = vec![false; self.specials.len()];
        let tb = text.as_bytes();
        for (i, &b) in tb.iter().enumerate() {
            for &k in &self.special_by_byte[b as usize] {
                present[k as usize] |= tb[i..].starts_with(self.specials[k as usize].0.as_bytes());
            }
        }
        for (k, (s, id, ty)) in self.specials.iter().enumerate() {
            if !present[k] || s.is_empty() || (!parse_special && *ty != USER_DEFINED) {
                continue;
            }
            let mut next = Vec::with_capacity(parts.len());
            for p in parts {
                match p {
                    Err(raw) if raw.contains(s.as_str()) => {
                        let mut rest = raw;
                        while let Some(i) = rest.find(s.as_str()) {
                            if i > 0 {
                                next.push(Err(&rest[..i]));
                            }
                            next.push(Ok(*id));
                            rest = &rest[i + s.len()..];
                        }
                        if !rest.is_empty() {
                            next.push(Err(rest));
                        }
                    }
                    other => next.push(other),
                }
            }
            parts = next;
        }
        // 2 and 3. pre-tokenize the raw spans; BPE each piece
        let mut out = Vec::new();
        for p in parts {
            match p {
                Ok(id) => out.push(id),
                Err(raw) => {
                    let pieces = match self.pre {
                        Pre::Qwen2 => pretokenize(raw),
                        Pre::Smollm => pretokenize_smollm(raw),
                    };
                    for piece in pieces {
                        self.bpe(piece, &mut out);
                    }
                }
            }
        }
        out
    }

    fn bpe(&self, piece: &str, out: &mut Vec<u32>) {
        // a byte without a token never merges (no merge names it: checked at load) and is dropped at the end, as
        // llama-vocab's fallback drops it: none of its UTF-8 bytes is a token on its own.
        if piece.len() > SHORT_PIECE {
            let mut syms: Vec<u32> = piece.bytes().map(|b| self.byte_id[b as usize]).collect();
            self.bpe_long(&mut syms);
            out.extend(syms.into_iter().filter(|&t| t != NO_TOKEN));
            return;
        }
        if let Some(ids) = self.cache.lock().unwrap_or_else(|e| e.into_inner()).get(piece) {
            out.extend_from_slice(ids);
            return;
        }
        let mut syms: Vec<u32> = piece.bytes().map(|b| self.byte_id[b as usize]).collect();
        self.bpe_short(&mut syms);
        syms.retain(|&t| t != NO_TOKEN);
        out.extend_from_slice(&syms);
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.len() >= WORD_CACHE {
            cache.clear();
        }
        cache.insert(piece.into(), syms.into_boxed_slice());
    }

    /// Merge by rescanning: the lowest-ranked adjacent pair, the leftmost on ties, until none is left.
    fn bpe_short(&self, syms: &mut Vec<u32>) {
        loop {
            let mut best: Option<(u32, usize, u32)> = None; // (rank, position, merged id)
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, id)) = self.merges.get(&pair(syms[i], syms[i + 1])) {
                    if best.is_none_or(|(r, _, _)| rank < r) {
                        best = Some((rank, i, id));
                    }
                }
            }
            match best {
                Some((_, i, id)) => {
                    syms[i] = id;
                    syms.remove(i + 1);
                }
                None => break,
            }
        }
    }

    /// The same merges as the rescan in `bpe`, in the same order, in O(n log n): every adjacent pair waits in a
    /// min-queue keyed by (rank, position of its left symbol). Symbols keep their first position and are linked
    /// left and right, so the smallest key is the lowest rank and, on a tie, the leftmost pair, as in the rescan.
    /// A queued pair whose symbols have since merged into something else is skipped when it comes up.
    fn bpe_long(&self, syms: &mut Vec<u32>) {
        let n = syms.len();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect(); // usize::MAX: none
        let mut next: Vec<usize> = (1..=n).collect(); // n: none
        let mut queue = BinaryHeap::new();
        let push = |q: &mut BinaryHeap<Reverse<(u32, usize, u32, u32)>>, syms: &[u32], i: usize, j: usize| {
            if let Some(&(rank, _)) = self.merges.get(&pair(syms[i], syms[j])) {
                q.push(Reverse((rank, i, syms[i], syms[j])));
            }
        };
        for i in 0..n.saturating_sub(1) {
            push(&mut queue, syms, i, i + 1);
        }
        while let Some(Reverse((_, i, a, b))) = queue.pop() {
            let j = next[i];
            // stale: `i` was merged away (its value no longer `a`, or it was the right half: `a` is then the
            // `NO_TOKEN` it was set to), or its right neighbour changed
            if j >= n || syms[i] != a || syms[j] != b || a == NO_TOKEN {
                continue;
            }
            syms[i] = self.merges[&pair(a, b)].1;
            syms[j] = NO_TOKEN;
            next[i] = next[j];
            if next[i] < n {
                prev[next[i]] = i;
            }
            if prev[i] != usize::MAX {
                push(&mut queue, syms, prev[i], i);
            }
            if next[i] < n {
                push(&mut queue, syms, i, next[i]);
            }
        }
        let mut k = 0;
        let mut out = Vec::with_capacity(n);
        while k < n {
            out.push(syms[k]);
            k = next[k];
        }
        *syms = out;
    }

    pub fn n_tokens(&self) -> usize {
        self.tokens.len()
    }

    pub fn token_type(&self, id: u32) -> Option<i32> {
        self.types.get(id as usize).copied()
    }

    pub fn id(&self, text: &str) -> Option<u32> {
        self.ids.get(text).copied()
    }
}

// ---------------------------------------------------------------- Qwen2's pre-tokenizer, written out ----------

fn is_num(c: char) -> bool {
    c.is_numeric() // Nd, Nl, No: \p{N}
}

const LETTER: u8 = 1;
const NUM: u8 = 2;
const SPACE: u8 = 4;

/// A character's classes for the pre-tokenizers, worked out once per character: `\p{L}` (`LETTER`), `\p{N}` (`NUM`),
/// `\s` (`SPACE`). ASCII, most of most text, needs no table search.
fn class(c: char) -> u8 {
    if c.is_ascii() {
        let b = c as u8;
        (b.is_ascii_alphabetic() as u8) | (b.is_ascii_digit() as u8) << 1 | (matches!(b, 9..=13 | b' ') as u8) << 2
    } else {
        (is_letter(c) as u8) | (is_num(c) as u8) << 1 | (c.is_whitespace() as u8) << 2
    }
}

/// The text's characters with their byte offsets and classes.
fn classed(text: &str) -> Vec<(usize, char, u8)> {
    text.char_indices().map(|(i, c)| (i, c, class(c))).collect()
}

/// Splits `text` as Qwen2's pattern does, alternatives tried in order at each position, first match wins (ECMAScript
/// semantics, backtracking written out): `'s|'t|'re|'ve|'m|'ll|'d` (either case) · `[^\r\n\p{L}\p{N}]?\p{L}+` ·
/// `\p{N}` · ` ?[^\s\p{L}\p{N}]+[\r\n]*` · `\s*[\r\n]+` · `\s+(?!\S)` · `\s+`.
pub fn pretokenize(text: &str) -> Vec<&str> {
    let cs = classed(text);
    let n = cs.len();
    let at = |i: usize| if i < n { Some(cs[i].1) } else { None };
    let off = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let fl = |i: usize| if i < n { cs[i].2 } else { 0 };
    let letter = |i: usize| fl(i) & LETTER != 0;
    // [^\s\p{L}\p{N}]: a character with none of the three classes
    let other = |i: usize| i < n && fl(i) == 0;
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i].1;
        let end = (|| {
            // 1. contractions: 's 't 're 've 'm 'll 'd, either case
            if c == '\'' {
                let l = |k: usize| at(i + k).map(|c| c.to_ascii_lowercase());
                match (l(1), l(2)) {
                    (Some('s' | 't' | 'm' | 'd'), _) => return i + 2,
                    (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => return i + 3,
                    _ => {}
                }
            }
            // 2. [^\r\n\p{L}\p{N}]?\p{L}+
            let lead = c != '\r' && c != '\n' && fl(i) & (LETTER | NUM) == 0;
            let s = if lead && letter(i + 1) { i + 1 } else { i };
            if letter(s) {
                let mut j = s;
                while letter(j) {
                    j += 1;
                }
                return j;
            }
            // 3. \p{N}
            if fl(i) & NUM != 0 {
                return i + 1;
            }
            // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
            let s = if c == ' ' && other(i + 1) { i + 1 } else { i };
            if other(s) {
                let mut j = s;
                while other(j) {
                    j += 1;
                }
                while matches!(at(j), Some('\r' | '\n')) {
                    j += 1;
                }
                return j;
            }
            // the whitespace run starting here
            let mut j = i;
            while fl(j) & SPACE != 0 {
                j += 1;
            }
            // 5. \s*[\r\n]+ : up to and including the run's last newline
            if let Some(k) = (i..j).rev().find(|&k| matches!(cs[k].1, '\r' | '\n')) {
                return k + 1;
            }
            // 6. \s+(?!\S) : the whole run at the end of the text, else all but its last character
            if j == n {
                return j;
            }
            if j - i >= 2 {
                return j - 1;
            }
            // 7. \s+
            j.max(i + 1)
        })();
        out.push(&text[off(i)..off(end)]);
        i = end;
    }
    out
}

// ---------------------------------------------------------------- SmolLM2's pre-tokenizer, written out ----------

/// `\p{N}` as llama.cpp's first pass sees it on the collapsed text: an ASCII digit, or a non-ASCII codepoint that is
/// a Number and not whitespace.
fn is_digit_piece(c: char) -> bool {
    if c.is_ascii() { c.is_ascii_digit() } else { !c.is_whitespace() && is_num(c) }
}

/// Splits `text` as llama.cpp's `smollm` pre-tokenizer does: digits cut out one by one, then GPT-2's pattern inside
/// each remaining piece.
pub fn pretokenize_smollm(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if is_digit_piece(c) {
            if start < i {
                gpt2_split(&text[start..i], &mut out);
            }
            out.push(&text[i..i + c.len_utf8()]);
            start = i + c.len_utf8();
        }
    }
    if start < text.len() {
        gpt2_split(&text[start..], &mut out);
    }
    out
}

/// `unicode_regex_split_custom_gpt2` over one piece, GPT-2's pattern
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)`.
/// The piece's end counts as the text's end for every lookahead, so a space before a digit stays alone.
fn gpt2_split<'a>(text: &'a str, out: &mut Vec<&'a str>) {
    let cs = classed(text);
    let n = cs.len();
    let at = |i: usize| if i < n { Some(cs[i].1) } else { None };
    let off = |i: usize| if i < n { cs[i].0 } else { text.len() };
    let fl = |i: usize| if i < n { cs[i].2 } else { 0 };
    let letter = |i: usize| fl(i) & LETTER != 0;
    let number = |i: usize| fl(i) & NUM != 0;
    let space = |i: usize| fl(i) & SPACE != 0;
    // [^\s\p{L}\p{N}]: every codepoint in range has flags, so only the end of the piece fails it.
    let other = |i: usize| i < n && fl(i) == 0;
    let (mut pos, mut prev) = (0usize, 0usize);
    let mut emit = |end: usize, prev: &mut usize| {
        if end > *prev {
            out.push(&text[off(*prev)..off(end)]);
        }
        *prev = end;
    };
    while pos < n {
        let c = cs[pos].1;
        if c == '\'' && pos + 1 < n {
            match (at(pos + 1), at(pos + 2)) {
                (Some('s' | 't' | 'm' | 'd'), _) => {
                    pos += 2;
                    emit(pos, &mut prev);
                    continue;
                }
                (Some('r'), Some('e')) | (Some('v'), Some('e')) | (Some('l'), Some('l')) => {
                    pos += 3;
                    emit(pos, &mut prev);
                    continue;
                }
                _ => {}
            }
        }
        let p2 = if c == ' ' { pos + 1 } else { pos };
        if letter(p2) || number(p2) || other(p2) {
            let class = |i: usize| if letter(p2) { letter(i) } else if number(p2) { number(i) } else { other(i) };
            pos = p2;
            while class(pos) {
                pos += 1;
            }
            emit(pos, &mut prev);
            continue;
        }
        let mut ws = 0;
        while space(pos + ws) {
            ws += 1;
        }
        if ws > 1 && pos + ws < n {
            pos += ws - 1; // \s+(?!\S): leave the last whitespace for the next piece
        } else if ws > 0 {
            pos += ws;
        } else {
            pos += 1;
        }
        emit(pos, &mut prev);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smollm_pretokenizer_shapes() {
        assert_eq!(pretokenize_smollm("Hello world"), ["Hello", " world"]);
        assert_eq!(pretokenize_smollm("it's DON'T"), ["it", "'s", " DON", "'", "T"]); // GPT-2's contractions are lower-case only
        assert_eq!(pretokenize_smollm("a 12b"), ["a", " ", "1", "2", "b"]); // a digit never takes the space
        assert_eq!(pretokenize_smollm("x\n\n  y"), ["x", "\n\n ", " y"]);
        assert_eq!(pretokenize_smollm("end  "), ["end", "  "]);
        assert_eq!(pretokenize_smollm("!!! ok"), ["!!!", " ok"]);
        assert_eq!(pretokenize_smollm("<|im_start|>"), ["<|", "im", "_", "start", "|>"]);
    }

    #[test]
    fn pretokenizer_shapes() {
        assert_eq!(pretokenize("Hello world"), ["Hello", " world"]);
        assert_eq!(pretokenize("it's DON'T"), ["it", "'s", " DON", "'T"]);
        assert_eq!(pretokenize("a  b"), ["a", " ", " b"]);
        assert_eq!(pretokenize("x\n\n  y"), ["x", "\n\n", " ", " y"]); // the space before a word joins the word
        assert_eq!(pretokenize("123"), ["1", "2", "3"]);
        assert_eq!(pretokenize("end  "), ["end", "  "]);
        assert_eq!(pretokenize("!!! ok"), ["!!!", " ok"]);
        assert_eq!(pretokenize(""), Vec::<&str>::new());
    }

    /// The priority queue merges exactly as the rescan does, on random strings over a small vocabulary whose merges
    /// overlap and tie-break (runs of one letter, a pair that competes with a longer one).
    #[test]
    fn long_merge_is_the_rescan() {
        let tokens: Vec<String> = ["a", "b", "c", "ab", "bc", "abc", "aa", "aaa", "ca", "cab", "aaaa", "bb"].map(String::from).to_vec();
        let merges: Vec<String> = ["a a", "b c", "a b", "ab c", "aa a", "c a", "ca b", "aa aa", "b b"].map(String::from).to_vec();
        let t = Tokenizer::new(tokens.clone(), vec![1; tokens.len()], &merges).unwrap();
        let mut x = 0x2545f4914f6cdd1du64;
        for len in 0..400 {
            let s: String = (0..len % 97)
                .map(|_| {
                    x ^= x << 13;
                    x ^= x >> 7;
                    x ^= x << 17;
                    ['a', 'b', 'c'][(x % 3) as usize]
                })
                .collect();
            let start: Vec<u32> = s.bytes().map(|b| t.byte_id[b as usize]).collect();
            let (mut short, mut long) = (start.clone(), start);
            t.bpe_short(&mut short);
            t.bpe_long(&mut long);
            assert_eq!(short, long, "{s}");
        }
    }

    /// `class` gives the same answers as the three functions it stands for, on every Unicode scalar value.
    #[test]
    fn classes_are_the_functions() {
        for c in (0..=0x10ffffu32).filter_map(char::from_u32) {
            let want = (is_letter(c) as u8) | (is_num(c) as u8) << 1 | (c.is_whitespace() as u8) << 2;
            assert_eq!(class(c), want, "{c:?}");
        }
    }

    #[test]
    fn byte_chars_are_gpt2s() {
        let b = byte_chars();
        assert_eq!((b[b'!' as usize], b[b' ' as usize], b[b'\n' as usize], b[0]), ('!', 'Ġ', 'Ċ', 'Ā'));
    }

    /// Every case llama.cpp b11192's own /tokenize produced (testing/tokenizer_oracle.py), token for token.
    #[test]
    #[ignore = "needs .models/Bonsai-1.7B-Q1_0.gguf + .models/oracle-tokenizer (testing/tokenizer_oracle.py); --release"]
    fn oracle_tokenizer() {
        tokenizer_oracle("Bonsai-1.7B-Q1_0.gguf", "oracle-tokenizer");
    }

    /// SmolLM2's vocabulary and the `smollm` pre-tokenizer, against llama-server running SmolLM2.
    #[test]
    #[ignore = "needs .models/SmolLM2-135M-Instruct-F16.gguf + .models/oracle-tokenizer-smollm (testing/tokenizer_oracle.py); --release"]
    fn oracle_tokenizer_smollm() {
        tokenizer_oracle("SmolLM2-135M-Instruct-F16.gguf", "oracle-tokenizer-smollm");
    }

    /// Encode speed on this repository's own text (docs and code) and on long single pieces, and a digest of every
    /// id produced, so a faster encoder can be shown to give the same ids: `cargo test --release --lib -- --ignored
    /// tokenizer_bench --nocapture`.
    #[test]
    #[ignore = "needs .models/Bonsai-1.7B-Q1_0.gguf and .models/SmolLM2-135M-Instruct-F16.gguf; --release"]
    fn tokenizer_bench() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut files: Vec<std::path::PathBuf> = Vec::new();
        for d in ["docs", "docs/modules", "bankML"] {
            for e in std::fs::read_dir(root.join(d)).unwrap().flatten() {
                let p = e.path();
                if p.extension().is_some_and(|x| x == "md" || x == "rs") && !p.ends_with("tokenizer.rs") {
                    files.push(p);
                }
            }
        }
        files.sort();
        let corpus: Vec<String> = files.iter().filter_map(|p| std::fs::read_to_string(p).ok()).collect();
        let bytes: usize = corpus.iter().map(String::len).sum();
        let long = ["a".repeat(4000), " ".repeat(4000), "\u{4e2d}".repeat(1500), "xyz".repeat(1500)];
        for gguf in ["Bonsai-1.7B-Q1_0.gguf", "SmolLM2-135M-Instruct-F16.gguf"] {
            let t0 = std::time::Instant::now();
            let t = Tokenizer::from_gguf(&root.join(".models").join(gguf)).unwrap();
            let load = t0.elapsed();
            let digest = |ids: &[u32], h: &mut u64| {
                for &i in ids {
                    *h = (*h ^ i as u64).wrapping_mul(0x100000001b3);
                }
            };
            let (mut h, mut n) = (0xcbf29ce484222325u64, 0usize);
            let mut best = f64::MAX;
            for round in 0..3 {
                let t1 = std::time::Instant::now();
                for text in &corpus {
                    let ids = t.encode(text, true);
                    if round == 0 {
                        n += ids.len();
                        digest(&ids, &mut h);
                    }
                }
                best = best.min(t1.elapsed().as_secs_f64());
            }
            let t2 = std::time::Instant::now();
            for s in &long {
                let ids = t.encode(s, false);
                digest(&ids, &mut h);
            }
            let long_t = t2.elapsed();
            eprintln!(
                "tokenizer bench {gguf}: load {:.0} ms; {} files, {:.2} MB -> {n} tokens in {:.1} ms best of 3 ({:.1} MB/s); 4 long pieces {:.1} ms; ids digest {h:016x}",
                load.as_secs_f64() * 1e3, corpus.len(), bytes as f64 / 1e6, best * 1e3, bytes as f64 / 1e6 / best, long_t.as_secs_f64() * 1e3
            );
        }
    }

    fn tokenizer_oracle(gguf: &str, sub: &str) {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(".models");
        let t = Tokenizer::from_gguf(&dir.join(gguf)).unwrap();
        let cases = std::fs::read_to_string(dir.join(sub).join("cases.jsonl")).unwrap();
        let (mut n, mut bad) = (0, Vec::new());
        for line in cases.lines() {
            let v = crate::serve::Json::parse(line).unwrap();
            let text = v.get("text").and_then(crate::serve::Json::as_str).unwrap().to_string();
            let sp = v.get("parse_special").and_then(crate::serve::Json::as_bool).unwrap();
            let want: Vec<u32> = match v.get("ids") {
                Some(crate::serve::Json::Arr(a)) => a.iter().map(|x| x.as_u64().unwrap() as u32).collect(),
                _ => panic!("ids"),
            };
            let got = t.encode(&text, sp);
            n += 1;
            if got != want {
                bad.push(format!("parse_special={sp} {:?}…: got {} tokens, llama.cpp {}", text.chars().take(40).collect::<String>(), got.len(), want.len()));
            }
        }
        eprintln!("tokenizer oracle ({gguf}, {:?}): {} of {n} cases token-identical to llama.cpp b11192", t.pre, n - bad.len());
        for b in bad.iter().take(10) {
            eprintln!("  differs: {b}");
        }
        assert!(bad.is_empty());
    }
}
