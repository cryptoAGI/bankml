#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""sAGI/selfsearch.py: bankML searching itself (ragesearch/1). Runs offline against a temporary state: a .memory, a
.history, a gitmind ledger and a log written here, plus the real repository. python3 testing/test_selfsearch.py"""
import json, os, sys, tempfile
from pathlib import Path

tmp = Path(tempfile.mkdtemp(prefix="bankml-selfsearch-"))
os.environ.update(BANKML_HOME=str(tmp), BANKML_UI_STATE=str(tmp / "savante"), BANKML_AGENTS=str(tmp / "agents"),
                  BANKML_OLLAMA="http://127.0.0.1:9")  # no Ollama: the dense leg must say so and BM25 answer alone
st, ag = tmp / "savante", tmp / "agents" / "scout"
(st / "memgit" / "scout-0000abcd" / ".gitmind").mkdir(parents=True)
ag.mkdir(parents=True)
(ag / "scout.memory").write_text(json.dumps({"text": "the quokka colony moved to the eastern ridge in spring"}) + "\n")
(ag / "scout.history").write_text(json.dumps({"user": "where is the heliotrope ledger kept", "assistant": "beside the vault"}) + "\n")
(st / "memgit" / "scout-0000abcd" / ".gitmind" / "ledger.jsonl").write_text(json.dumps({"event": "rollback", "rev": "c4b379c", "note": "quokka note removed then restored"}) + "\n")
(tmp / "serve.log").write_text("serve: listening on 127.0.0.1:18093\nserve: receipt written for zanzibar-probe request\n" * 8)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sAGI"))
import selfsearch as SS  # noqa: E402

fails = 0
def check(name, ok):
    global fails
    print(("PASS " if ok else "FAIL ") + name); fails += 0 if ok else 1

def top(q, corpora=SS.CORPORA):
    env = SS.search(q, 5, corpora)
    return env, [r["corpus"] for r in env["results"]]

env, c = top("quokka colony ridge"); check("a .memory note is found", c[:1] == ["memory"])
env, c = top("heliotrope ledger kept"); check("a .history exchange is found", "history" in c[:2])
env, c = top("quokka rollback restored", ("gitmind",)); check("a gitmind ledger entry is found", c[:1] == ["gitmind"])
env, c = top("zanzibar probe receipt", ("logs",)); check("a diagnostic log line is found", c[:1] == ["logs"])
env, c = top("mindx persona belief who am I", ("persona",)); check("mindx.persona is a corpus", c and any("mindx.persona" in r["title"] for r in env["results"]))
env, c = top("sampler penalties", ("code", "docs")); check("bankML's own code and docs", c and set(c) <= {"code", "docs"})
# not the example in docs/modules/selfsearch.md: quoted there, it finds that page
env, c = top("knitting mittens from alpaca yarn"); check("an unrelated question brings none", c == [])
env, _ = top("quokka colony ridge")
check("the ragesearch/1 envelope", env["standard"] == "ragesearch/1" and env["fusion"] == {"method": "rrf", "k": 60} and "bm25" in env["legs"])
check("no Ollama: the dense leg says why, the search still answers", env["legs"].get("dense", {}).get("ok") is False and env["results"])
t, ids = SS.passages("quokka colony ridge", 2); check("passages(): the console's (text, ids) shape", t.startswith("SELF-SEARCH") and ids and ids[0].startswith("memory:"))
check("passages(): k 0 and a question of stop words bring none", SS.passages("quokka", 0) == ("", []) and SS.passages("what is the", 3) == ("", []))
print(f"\n{'PASS' if not fails else 'FAIL'} selfsearch ({fails} failed)")
sys.exit(1 if fails else 0)
