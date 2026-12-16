# selfsearch — bankML searching itself

**Code:** [`sAGI/selfsearch.py`](../../sAGI/selfsearch.py)

[`sAGI/selfsearch.py`](../../sAGI/selfsearch.py) (stdlib only) · standard: [ragesearch/1](https://github.com/GATERAGE/ragebar/blob/main/RAGESEARCH.md)
· engine: [`sAGI/ragesearch.py`](../../sAGI/ragesearch.py), vendored unchanged from GATERAGE/ragebar.

RAGE search over what bankML is made of and what it has done, so a question about bankML is answered from bankML.

| corpus | what | passages |
|---|---|---|
| `code` | `sAGI/*.py`, `bankML/**/*.rs`, `capi/**/*.rs`, `tools/*.py` | 60-line windows, titled `file:line` |
| `docs` | README, CHANGELOG, llms.txt, `docs/**/*.md` | 200 words |
| `context` | `sAGI/personas/*.context` (tools/context.py) | its chunks, with their sources |
| `persona` | `sAGI/personas/*.persona` and each agent's — `mindx.persona` among them | one per belief, desire, intention… |
| `logs` | `serve.log`, `ui-*.log`, `logs/`, `carrier.log`, `scientific.diagnostic` | the newest 64 KB, 200 words |
| `memory` | every `.memory` (console windows, agents) | one per note |
| `history` | `savante.history`, `console.jsonl`, each agent's `.history` | one per exchange (newest 300) |
| `gitmind` | the gitmind ledgers of `.memory`'s versions (memgit) and of each agent's repository | one per event |

**Why gitmind is in it.** gitmind keeps an LLM's `.memory` and `.history` as versions: every add, removal and
rollback is a commit and a ledger line. RAGE makes recalling them fast. Embeddings bring the meaning.

**Legs.** `bm25` always. `dense`: bge-m3 (1024 d) through `embed.py` over the passages already embedded; the missing
ones are embedded in the background (8 at a time, 64 per search) into `<state>/selfsearch.emb`, keyed by
`embed.content_hash` (model ‖ digest ‖ dims ‖ text). Fused by reciprocal rank (k = 60). Every leg reports itself: no
Ollama, no bge-m3, too little memory or "not loaded" in the console all say so, and BM25 answers alone.

**Relevance.** The index always holds every corpus (one idf for all of bankML), a passage must score ≥ 2.5 and hold
half the question's own words. "A recipe for banana bread" brings nothing.

```
python3 sAGI/selfsearch.py "how does serve write a receipt"            # all corpora
python3 sAGI/selfsearch.py "rollback" --corpus gitmind,memory --json   # the ragesearch/1 envelope
```

In the console: Advanced → **self-search** (`self_k`, default 2, up to 6). Private: nothing leaves the machine but
a request to the local Ollama.
