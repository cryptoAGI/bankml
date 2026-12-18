# SPDX-License-Identifier: MIT OR Apache-2.0
"""The DeltaVerse substrate layer for Savante's pages: one bundle, every vendored file checked first.

sAGI/substrate/ holds a byte-for-byte copy of DeltaVerse substrates (MIT, vendor/LICENSE-DeltaVerse), exported by
DeltaVerse's scripts/export-bankml-substrate.mjs with SUBSTRATE.json pinning each file by its git blob sha. A file
that does not match its pin is left out of the bundle and reported, never run: the same rule as the model pin. The
adapter (savante_substrate.js, ours) is the one file not pinned there; it is in this repository's history.

  load_js()  the `_js` for Gradio 3's demo.load: Gradio serves no page scripts of ours, so the bundle travels inside
             the function and is evaluated once (the DreamKnob bundle travels the same way)
  bundle()   the bundle as text, for view.py's fixed /substrate.js route
  check()    [(file, ok, why)] for every pinned file (also: python3 sAGI/substrate.py)
  console_js(), console_css()  bankML.substrate (sAGI/substrate/bankml.substrate) for the bankML console: the same
             verified files, bankML's own layer first, and the styles as a file, since the console's CSP allows no
             injected <style>
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

DIR = Path(__file__).resolve().parent / "substrate"
MANIFEST = DIR / "SUBSTRATE.json"
ADAPTER = DIR / "savante_substrate.js"
BANKML = DIR / "bankml.substrate"
# bankML's own copy of the ground, which can spell Savante's and bankML's words (not pinned: it is ours, in this
# repository's history, like the adapter; the same file as hf/space/deltaverse-substrate.js)
WORDMARK = DIR / "wordmark.js"
# Savante's word for the ground, and what each letter stands for (shown when the pointer is on it)
SAVANTE = {"word": "SAVANTE", "acronym": [
    ["Savante's canon", "signed records", "sovereign on your machine"],
    ["agents at work", "answers with receipts", "attested by Merkle roots"],
    ["verified models", "voice", "views on the LAN"],
    ["a .history of every turn", "a .memory it keeps", "accountable answers"],
    ["no cloud needed", "nothing hidden", "notes you can read"],
    ["THOT", "transparent receipts", "trust that is checked"],
    ["exact answers from bankML", "embeddings kept here", "every turn kept"],
]}


def _blob(b: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def manifest() -> dict:
    try:
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def check(m: dict | None = None) -> list:
    """Each pinned file: (file, ok, why). Only a name the manifest lists, and only inside DIR."""
    m = m if m is not None else manifest()
    out = []
    for f in m.get("files", []):
        p = (DIR / f["file"]).resolve()
        if DIR not in p.parents:
            out.append((f["file"], False, "outside the substrate directory"))
            continue
        try:
            b = p.read_bytes()
        except OSError:
            out.append((f["file"], False, "missing"))
            continue
        ok = _blob(b) == f.get("git_blob") and hashlib.sha256(b).hexdigest() == f.get("sha256")
        out.append((f["file"], ok, "pinned" if ok else "does not match its pin"))
    return out


def bundle(word: dict | None = None) -> str:
    """The verified vendored files, then the adapter; '' when there is no manifest or no adapter. With `word` (such as
    SAVANTE) the ground is wordmark.js spelling it, with its letters' meanings; without, DeltaVerse's pinned ground."""
    m = manifest()
    if not m:
        return ""
    good = {f for f, ok, _ in check(m) if ok}
    parts = []
    for f in m.get("files", []):
        if f["file"] in good:
            parts.append(f"/* {f['file']} · DeltaVerse {m.get('commit', '')[:7]} {f['source']} · git {f['git_blob'][:12]} */\n"
                         + (DIR / f["file"]).read_text(encoding="utf-8"))
        else:
            parts.append(f"console.warn('bankml substrate: {f['file']} refused (does not match its pin)');")
    try:
        parts.append(ADAPTER.read_text(encoding="utf-8"))
    except OSError:
        return ""
    # the manifest goes to the page without the per-file pins: it needs the layers, not the hashes
    page = {k: m[k] for k in ("ground", "layers", "default_layer", "commit") if k in m}
    # a layer whose file was refused is not offered
    ok_globals = {f["global"] for f in m.get("files", []) if f["file"] in good}
    if word:
        try:
            parts.append("/* wordmark.js · bankML's copy of the DeltaVerse ground, spelling " + word["word"] + " */\n"
                         + WORDMARK.read_text(encoding="utf-8"))
            g = dict(m.get("ground") or {})
            page["ground"] = {**g, "id": "wordmark", "file": "wordmark.js", "global": "DVWordmark", "label": word["word"],
                              "opts": {**g.get("opts", {"demo": True, "scale": 1.35, "depth": 0.62}),
                                       "word": word["word"], "acronym": word.get("acronym", [])},
                              "note": f"{word['word']}: triangulated letters; grows with attention, pulses on each receipt"}
            ok_globals.add("DVWordmark")
        except OSError:
            pass   # no copy: the pinned DeltaVerse ground, as before
    if page.get("ground", {}).get("global") not in ok_globals:
        page.pop("ground", None)
    page["layers"] = [l for l in page.get("layers", []) if l["id"] == "none" or l.get("global") in ok_globals]
    parts.append("window.bkSubstrateManifest = " + json.dumps(page) + ";")
    return "\n;\n".join(parts)


def bankml() -> dict:
    """bankML.substrate, read from disk; {} when it is missing or not JSON."""
    try:
        return json.loads(BANKML.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def console_js() -> str:
    """The bundle for the bankML console: every verified file and the adapter, then bankML's own layer, then boot."""
    src, b = bundle(), bankml()
    if not src or not b:
        return ""
    try:
        own = (DIR / "bankml_substrate.js").read_text(encoding="utf-8")
    except OSError:
        return ""
    page = {k: b[k] for k in ("key", "default_layer", "default_mode", "banner", "skin")}
    return "\n;\n".join([
        src, own,
        "window.bkSubstrateManifest = Object.assign({}, window.bkSubstrateManifest, " + json.dumps(page) + ", { layers: ["
        + json.dumps(b["layer"]) + "].concat(window.bkSubstrateManifest.layers) });",
        # both style blocks come from /substrate.css: these ids tell the modules that their CSS is already here
        "['bks-css','dv-emergent-menu-css'].forEach(function (id) { if (!document.getElementById(id)) { "
        "var m = document.createElement('meta'); m.id = id; document.head.appendChild(m); } });",
        "BankMLSubstrate.boot(window.bkSubstrateManifest);"])


def _css_in(js: str, start: str) -> str:
    """The CSS a module would inject: the single-quoted strings of the array that follows `start`, unescaped."""
    i = js.index(start) + len(start)
    body = js[i:js.index("].join(", i)]
    return "\n".join(re.sub(r"\\(.)", r"\1", s) for s in re.findall(r"'((?:[^'\\]|\\.)*)'", body))


def console_css() -> str:
    """The menu's and the adapter's styles, read out of the verified files, then the skin."""
    good = {f for f, ok, _ in check() if ok}
    try:
        out = [(DIR / "bankml_skin.css").read_text(encoding="utf-8")]
        out.insert(0, _css_in(ADAPTER.read_text(encoding="utf-8"), "var CSS = ["))
        if "vendor/emergent-menu.js" in good:
            out.insert(0, _css_in((DIR / "vendor" / "emergent-menu.js").read_text(encoding="utf-8"), "st.textContent = [").replace("\n", ""))
    except (OSError, ValueError):
        return ""
    return "\n".join(out)


def load_js(host: str = "#bk-head", chat: str = "#bk-chat", word: dict | None = SAVANTE) -> str:
    src = bundle(word)
    if not src:
        return "() => []"
    return ("() => { try { if (!window.bkSubstrate) (0, eval)(" + json.dumps(src) + "); "
            "bkSubstrate.boot({ manifest: window.bkSubstrateManifest, host: " + json.dumps(host) + ", chat: " + json.dumps(chat) + " }) } "
            "catch (e) { console.warn('bankml substrate', e) } return [] }")


if __name__ == "__main__":
    rows = check()
    for f, ok, why in rows:
        print(f"{'ok ' if ok else 'BAD'} {f}: {why}")
    m = manifest()
    print(f"DeltaVerse {m.get('commit', '?')[:7]} · ground {m.get('ground', {}).get('id', '—')} · layers "
          + ", ".join(l["id"] for l in m.get("layers", [])))
    sys.exit(0 if rows and all(ok for _, ok, _ in rows) else 1)
