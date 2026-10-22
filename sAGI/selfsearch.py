#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""bankML searching itself: RAGE search (the ragesearch/1 standard, sAGI/ragesearch.py, vendored unchanged from
GATERAGE/ragebar) over bankML's own sources, so bankML can refer to its own making and its own running.

The corpora (`CORPORA`), each a named source of passages with where it came from:
  code      bankML's code: sAGI/*.py, bankML/**/*.rs, capi, tools — in windows of 60 lines
  docs      README, CHANGELOG, TECHNICAL and docs/**/*.md
  context   the persona's .context (tools/context.py), the passages the console already used
  persona   the personas, sAGI/personas/*.persona — mindx.persona among them — one passage per belief/desire/…
  logs      diagnostic logs: serve.log, ui-*.log, logs/, carrier.log, scientific.diagnostic (their newest 64 KB)
  memory    every .memory: the console's windows and each agent's notes
  history   every .history: Savante's, the console's (console.jsonl) and each agent's (newest 300 exchanges)
  gitmind   the gitmind ledgers of .memory's versions (memgit) and of the agents' own repositories

gitmind keeps an LLM's .memory and .history as versions; RAGE makes recalling them fast; embeddings bring the meaning.
Two legs, fused by rank (RRF k = 60): `bm25`, always, and `dense`, bge-m3 through embed.py (the model mindX uses, 1024
dimensions, local Ollama) over the passages already embedded. Missing vectors are embedded in the background, a batch
at a time, cached in <state>/selfsearch.emb keyed by embed.content_hash (model ‖ digest ‖ dims ‖ text); a search never
waits for them. Without Ollama or bge-m3 the dense leg says why and BM25 answers alone.

Private by construction: .memory, .history and the logs never leave this machine; nothing here sends anything anywhere
but the local Ollama. Stdlib only.
    python3 sAGI/selfsearch.py "how does the sampler draw tokens" [--corpus code,docs] [--json]"""
from __future__ import annotations

import json, os, sys, threading, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ragesearch as rs  # noqa: E402

REPO = HERE.parent
HOME = Path(os.environ.get("BANKML_HOME", Path.home() / ".local" / "share" / "bankml")).expanduser()
STATE = Path(os.environ.get("BANKML_UI_STATE", HOME / "savante")).expanduser()
AGENTS = Path(os.environ.get("BANKML_AGENTS", HOME / "agents")).expanduser()
CACHE = STATE / "selfsearch.emb"
CORPORA = ("code", "docs", "context", "persona", "logs", "memory", "history", "gitmind")
CODE_LINES, WORDS = 60, 200
TAIL_BYTES, HISTORY_N, LEDGER_N = 65536, 300, 200
THRESHOLD = 2.5          # the console's .context rule: a passage about the question scores 3.5 and more, common words ~1.3
BATCH, PER_RUN = 8, 64   # background embedding: texts per call, passages per search
_IDX: dict = {}
_VEC: dict = {}
_VEC_M = {"m": None}
_RUN = {"on": False}


def _read(p: Path, tail: int = 0) -> str:
    try:
        if tail and p.stat().st_size > tail:
            with p.open("rb") as f:
                f.seek(-tail, 2)
                return f.read().decode("utf-8", "replace").split("\n", 1)[-1]
        return p.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _jsonl(p: Path, n: int) -> list:
    out = []
    for line in _read(p, TAIL_BYTES * 4).splitlines()[-n:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def _rel(p: Path) -> str:
    for base, tag in ((REPO, ""), (HOME, "~bankml/")):
        try:
            return tag + str(p.relative_to(base))
        except ValueError:
            pass
    return p.name


def _files(name: str) -> list:
    if name == "code":
        fs = sorted(HERE.glob("*.py")) + sorted((REPO / "bankML").rglob("*.rs")) + sorted((REPO / "capi").rglob("*.rs")) \
            + sorted((REPO / "tools").glob("*.py"))
        return [f for f in fs if "__pycache__" not in f.parts and "target" not in f.parts]
    if name == "docs":
        return [p for p in (REPO / "README.md", REPO / "CHANGELOG.md", REPO / "llms.txt") if p.exists()] + sorted((REPO / "docs").rglob("*.md"))
    if name == "context":
        return sorted((HERE / "personas").glob("*.context"))
    if name == "persona":
        return sorted((HERE / "personas").glob("*.persona")) + sorted(AGENTS.glob("*/*.persona"))
    if name == "logs":
        return [p for p in [HOME / "serve.log", *sorted(HOME.glob("ui-*.log")), *sorted((HOME / "logs").glob("*")),
                            STATE / "carrier.log", STATE / "scientific.diagnostic"] if p.is_file()]
    if name == "memory":
        return sorted(STATE.rglob("*.memory")) + sorted(AGENTS.glob("*/*.memory"))
    if name == "history":
        return [p for p in [STATE / "savante.history", STATE / "console.jsonl", *sorted(AGENTS.glob("*/*.history"))] if p.is_file()]
    if name == "gitmind":
        return sorted(STATE.glob("memgit/*/.gitmind/ledger.jsonl")) + sorted(AGENTS.glob("*/.gitmind/ledger.jsonl"))
    return []


def _passages(name: str, f: Path) -> list:
    src = _rel(f)
    if name == "code":
        lines = _read(f).splitlines()
        return [{"title": f"{src}:{i + 1}", "text": "\n".join(lines[i:i + CODE_LINES])}
                for i in range(0, len(lines), CODE_LINES) if "".join(lines[i:i + CODE_LINES]).strip()]
    if name == "context":
        try:
            ch = json.loads(_read(f)).get("chunks") or []
        except ValueError:
            ch = []
        return [{"title": c.get("title", ""), "text": c.get("text", ""), "source": c.get("source") or c.get("id")} for c in ch]
    if name == "persona":
        try:
            p = json.loads(_read(f))
        except ValueError:
            return []
        out = []
        for key, items in p.items():
            for it in items if isinstance(items, list) else [items]:
                if isinstance(it, dict):
                    body = " ".join(str(v) for k, v in it.items() if k != "source" and isinstance(v, (str, int, float)))
                    if body.strip():
                        out.append({"title": f"{src} · {key}", "text": body, "source": it.get("source")})
                elif isinstance(it, str) and len(it) > 20:
                    out.append({"title": f"{src} · {key}", "text": it})
        return out
    if name in ("memory", "history", "gitmind"):
        out = []
        for i, r in enumerate(_jsonl(f, LEDGER_N if name == "gitmind" else HISTORY_N)):
            if name == "memory":
                t = str(r.get("text", ""))
            elif name == "history":
                t = "\n".join(str(r.get(k, "")) for k in ("user", "question", "assistant", "answer") if r.get(k))
            else:
                t = " ".join(f"{k}={v}" for k, v in r.items() if isinstance(v, (str, int, float)))
            if t.strip():
                out.append({"title": f"{src} #{i}" + (f" · {r.get('at') or r.get('ts') or ''}" if (r.get("at") or r.get("ts")) else ""), "text": t})
        return out
    text = _read(f, TAIL_BYTES if name == "logs" else 0)
    return [{"title": f"{src} §{i}", "text": c} for i, c in enumerate(rs.chunk_words(text, WORDS))]


def index(names: tuple = CORPORA) -> dict:
    """The BM25 index over `names`, rebuilt only when a file under them changed (size + mtime)."""
    files = [(n, f) for n in names for f in _files(n)]
    sig = tuple((n, str(f), *(lambda s: (s.st_size, s.st_mtime_ns))(f.stat())) for n, f in files if f.exists())
    key = tuple(names)
    hit = _IDX.get(key)
    if hit and hit["sig"] == sig:
        return hit
    ps = []
    for n, f in files:
        for i, p in enumerate(_passages(n, f)):
            ps.append({**p, "id": f"{n}:{_rel(f)}#{i}", "corpus": n, "file": _rel(f)})
    _IDX[key] = hit = {"sig": sig, "bm25": rs.BM25(ps), "passages": ps,
                       "count": {n: sum(1 for p in ps if p["corpus"] == n) for n in names}}
    return hit


# ── the dense leg: bge-m3 vectors cached beside the console's state ──────────────────────────────────────────────
def _vectors() -> dict:
    try:
        m = CACHE.stat().st_mtime_ns
    except OSError:
        return _VEC
    if _VEC_M["m"] != m:
        import embed as E
        for line in _read(CACHE).splitlines():
            try:
                r = json.loads(line)
                _VEC[r["h"]] = E._unpack(r["v"])
            except (ValueError, KeyError):
                pass
        _VEC_M["m"] = m
    return _VEC


def _embed_missing(ps: list):
    """Embed up to PER_RUN passages that have no vector yet, in the background, one batch at a time."""
    if _RUN["on"]:
        return
    _RUN["on"] = True

    def run():
        try:
            import embed as E
            have = _vectors()
            todo = [p for p in ps if E.content_hash(p["text"][:E.MAX_CHARS]) not in have][:PER_RUN]
            for i in range(0, len(todo), BATCH):
                part = todo[i:i + BATCH]
                vs = E.embed([p["text"] for p in part], block=False)
                STATE.mkdir(parents=True, exist_ok=True)
                with CACHE.open("a", encoding="utf-8") as fh:
                    for p, v in zip(part, vs):
                        h = E.content_hash(p["text"][:E.MAX_CHARS])
                        _VEC[h] = v
                        fh.write(json.dumps({"h": h, "v": E._pack(v)}) + "\n")
        except Exception:  # noqa: BLE001 — Unavailable, busy, no memory: the next search tries again
            pass
        finally:
            _RUN["on"] = False
    try:
        threading.Thread(target=run, daemon=True).start()
    except RuntimeError:
        _RUN["on"] = False


def leg_dense(q: str, ix: dict, background: bool = True, allow_load: bool = True, want=None) -> rs.Leg:
    lg = rs.Leg("dense", "bge-m3 1024d cosine (local Ollama, embed.py)")
    try:
        import embed as E
    except Exception as e:  # noqa: BLE001
        return lg.fail(f"embed.py: {e}")
    st = E.status()
    if not st.get("ready"):
        return lg.fail(st.get("why", "not ready"))
    if not allow_load and not st.get("loaded"):
        return lg.fail(f"{E.MODEL} is not loaded: words only (the memory stays with the model)")
    vs = _vectors()
    if background:
        _embed_missing(ix["passages"])
    qv = E.query_vector(q)
    if qv is None:
        return lg.fail("pending: the model is busy")
    scored = []
    for p in ix["passages"]:
        if want and p["corpus"] not in want:
            continue
        v = vs.get(E.content_hash(p["text"][:E.MAX_CHARS]))
        if v is not None:
            scored.append((E.cosine(qv, v), p["id"]))
    scored.sort(key=lambda x: -x[0])
    return lg.done([i for _, i in scored[:40]], f"{len(scored)} of {len(ix['passages'])} passages embedded")


def search(q: str, k: int = 6, corpora: tuple = CORPORA, dense: bool = True, allow_load: bool = True) -> dict:
    """RAGE search over bankML's own sources: the ragesearch/1 envelope. The index always holds every corpus, so a
    word's rarity (idf) is measured against all of bankML and the threshold means the same whichever corpora are asked;
    the corpora asked for are a filter on what is returned."""
    ix = index(CORPORA)
    want = set(corpora)
    bm = rs.Leg("bm25", "BM25 k1=1.2 b=0.75")
    terms = rs.query_terms(q)
    need = 1 if len(terms) < 2 else (len(terms) + 1) // 2   # half the question's own words, in one passage
    keep = []
    for i, sc in ix["bm25"].scores(q):
        if sc < THRESHOLD:
            break
        if ix["passages"][i]["corpus"] not in want:
            continue
        if sum(1 for t in terms if t in ix["bm25"].tf[i]) >= need:
            keep.append(ix["passages"][i]["id"])
        if len(keep) >= 40:
            break
    bm.done(keep)
    legs = [bm]
    if dense and bm.ids:  # meaning ranks what words already found relevant at all; a question about nothing here brings none
        legs.append(leg_dense(q, ix, allow_load=allow_load, want=want))
    by = {p["id"]: p for p in ix["passages"]}
    items = {pid: {"title": p["title"], "corpus": p["corpus"], "file": p["file"], "source": p.get("source"),
                   "snippet": p["text"][:400]} for pid, p in by.items()}
    return rs.envelope(q, legs, items, {"name": "bankml.self", "corpus": list(corpora),
                                        "documents": {n: ix["count"].get(n, 0) for n in corpora},
                                        "passages": len(ix["passages"])}, k=k)


def passages(q: str, k: int, heading: str = "SELF-SEARCH — bankML's own sources that match this question (RAGE):",
             corpora: tuple = CORPORA) -> tuple[str, list]:
    """The console's late-message shape: (text, ids), ("", []) when nothing matches or k is 0."""
    if k <= 0 or not rs.query_terms(q):
        return "", []
    env = search(q, k, corpora)
    if not env["results"]:
        return "", []
    body = "\n".join(f"- [{r['corpus']}: {r['title']}] {' '.join(r['snippet'].split())[:360]}" for r in env["results"])
    return f"{heading}\n{body}", [r["id"] for r in env["results"]]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="bankML searching itself (ragesearch/1)")
    ap.add_argument("query")
    ap.add_argument("--corpus", default=",".join(CORPORA), help="comma-separated: " + ",".join(CORPORA))
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    t0 = time.monotonic()
    env = search(a.query, a.k, tuple(c for c in a.corpus.split(",") if c in CORPORA), dense=not a.no_dense)
    if a.json:
        print(json.dumps(env, indent=1))
    else:
        print("legs: " + " · ".join(f"{n} {'ok' if l['ok'] else l.get('error')} {l['n']} {l['ms']} ms"
                                     for n, l in env["legs"].items()) + f" · {env['corpus']['documents']}")
        for r in env["results"]:
            print(f"{r['rrf']:.4f} {r['ranks']} [{r['corpus']}] {r['title']}")
        print(f"{(time.monotonic() - t0) * 1000:.0f} ms")
