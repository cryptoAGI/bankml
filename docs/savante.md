# Using Savante

Her page: [`sAGI/savante.py`](../sAGI/savante.py). The read-only page: [`sAGI/view.py`](../sAGI/view.py).

Savante is the review office of the mindX DAIO: an agent defined by a signed canon, not by a model. With bankml she
runs on your own computer, and every answer she gives carries a receipt.

**Savante in public:**
- [Savante on Hugging Face](https://huggingface.co/spaces/PYTHAI/savante): the public office (chat, canon, integrity);
- [the sAGI skill](https://huggingface.co/spaces/PYTHAI/savante/blob/main/skills/sagi/SKILL.md) she runs;
- [Savante's loop](https://huggingface.co/datasets/PYTHAI/savante-loop): her public questions and answers, as a dataset;
- [the sAGI engine](https://github.com/cryptoAGI/sagi): the verdict contract, enforced in code;
- [Savante's canon](https://github.com/cryptoAGI/savante): persona, charter, facets and ledger.

**Install and start** (details in **[usage.md](usage.md)**; new to Savante? **[playback.md](playback.md)**):

```sh
git clone https://github.com/cryptoAGI/bankml && cd bankml
chmod +x install.sh # once, if your copy lost the executable bit (a zip download, some file systems)
./install.sh        # check, build, fetch llama.cpp b11192 (sha256-checked), import and verify Bonsai-8B, start Savante
```

The installer runs the same steps you can run by hand: build bankml, verify the model
(`bankml verify … --fork FORK.json` → play), and start the gate (`bankml serve … --spawn llama-server`), which
refuses any file but the verified one.

**Talk to Savante**: open **http://127.0.0.1:7873** (`./install.sh start` if it is not running).
Type a question and press **Send**. A timer runs from the press of Send until the answer is complete: the first turn on
a laptop spends about 2 minutes reading Savante's system prompt, then writes a few tokens a second. The chat shows the
answer alone. When it was sent, the time to the first token, the total time and the receipt (the verified model's
sha256 and the sha256 of the answer, checked ✓) are on the **Admin** tab under *the last answer*, and in `.history`.
To ask for a review, start with *"review:"*.
- **`.prompt`** chooses what carries the conversation: the persona's own system prompt (default), the `sAGI.prompt`
  facet, or the Hugging Face Space's template.
- **`.history`** (`~/.local/share/bankml/savante/savante.history`) records every exchange with its timestamps,
  response times and receipt. The **.history** tab shows them all, newest first, with a **ragebar**: type and the
  exchanges are ranked by RAGE retrieval (mindX's `rage.py` when present, the same BM25 built in otherwise).
- **Responses** steps through every answer (⤒ ▲ ▼ ⤓). **📋 copy** puts the answer on the clipboard, **➕ save to
  .memory** keeps it, and **🔏 proof** gives the inclusion proof for that one exchange.
- **`.memory`** (`savante.memory`) holds the notes you keep, and keeps its versions: every add and remove is a commit
  in a private git repository of its own (`<state>/memgit/`), watched by the vendored gitmind, and the tab restores any version
  (`BANKML_MEMORY_GIT=0` turns it off). With *use .memory* on, they go into the system prompt,
  labelled as your notes, never as evidence.
- **Metrics** is computed from `.history`: time to first token, response time, prefill and writing speed (median, p90,
  mean), how many answers match their receipt, and the commitments.
- **Proof of data, not the data.** `.history` and `.memory` never leave the laptop. What can be shared is their
  commitment (a Merkle root over the lines and a CIDv1 of the file), and an inclusion proof for any one exchange
  that checks against the root without revealing the rest.
- **Agents**: derive your own agent from Savante's template with its own `.persona`, `.prompt`, card and ledger
  (keccak256 doctrine root, built exactly as Savante's binder builds hers). Build its **THOT bundle** (the dataset an
  iNFT points to: history and memory committed by digest, lineage by generation), and **publish** it to PostgreSQL
  (pgvector/pgvectorscale) or **load** a published one back, verified byte for byte. Savante's canon is never written.
- **iNFT**: plan and simulate an `iNFT_7857` mint from the agent's THOT bundle, get the unsigned transaction (you sign
  it), mint on a local devnet, or load an agent back from a token, verified back to the minted generation.
- **Models, imported without friction**: Bonsai-8B arrives by itself on first run. The **Models** tab (or `python3
  sAGI/models.py`) imports from a curated catalogue (Bonsai 1-bit and ternary, Qwen3 0.6B–8B, SmolLM2/3, Granite), from
  any Hugging Face GGUF by URL, or from Ollama (search ollama.com, or adopt a local model with no download). Each file
  is kept only if its sha256 equals the publisher's, then guarded and pinned, and the carrier switches with rollback.
  Open-source licences only: Gemma and Llama are refused. Standard formats (Q4_K_M, Q8_0, …) play through the same
  verified gateway as bankml's 1-bit and ternary models.
- **Savante speaks**: her card plays an introduction for new participants, **the reading** (bankml's thesis from
  docs/TECHNICAL.md) and her voice examples, pre-rendered in her own voice and committed to this repository, with
  one-file exports. How to listen: **[playback.md](playback.md)**.
- **The aivatar**: click the portrait for the agent's card, with every aspect of its persona, its verifiable identity
  (hashes, doctrine root, THOT) and its ledgered files. Choose the portrait, or upload one for a derived agent.
- Panels resize from a refined corner handle. The side panel drags to either side (drop zones appear) or swaps with ⇄.

**Let others watch**: `python3 sAGI/view.py --host 0.0.0.0` gives a read-only page at
**http://&lt;your LAN address&gt;:7874**. It shows the live testing, the release records, CI, the machine's load and
Savante's ledger, and the commitments of `.history` and `.memory` (never their content), in draggable, resizable
panels. It is the standard library, not Gradio, so it is safe to put on a network.

Savante's canon (`~/cryptoAGI/savante`) is only ever read. Before she speaks, the UI re-hashes every file her iNFT ledger
(`savante.commitments.json`) commits to, and it refuses if her persona does not verify. Nothing is minted.
