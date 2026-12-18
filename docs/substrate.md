# The substrate: the DeltaVerse under bankML's and Savante's pages

Two pages of one idea: **[bankML.substrate](#bankmlsubstrate-the-console)** under the bankML console (7875), and
**[Savante's](#savantes-pages)** under hers (7873, 7874).

## bankML.substrate: the console

The console wears the skin of [deltaverse.pythai.net](https://deltaverse.pythai.net) (its black-to-indigo ground, cyan,
violet and amber, Fibonacci spacing and corner marks) over the DELTAVERSE ground, with bankML's own layer between them
and the page. That layer draws only what happened:

| drawn | is |
|---|---|
| the lattice | the 256 bits of the sha256 pin of the model that is answering: `+` one, `−` zero. No verified model: dots |
| the wave | your question, until its first token |
| the ticks, under the bar | one per piece of the answer, placed when it arrived; the gaps are the engine's pace |
| the seal | the answer's sha256, computed in the page from the text received, as 64 spokes. It closes when the receipt agrees. When it does not, it is red, stays open, and the page's edge turns red |
| the breath | the engine's measured CPU share; still when it was not measured |

`◳ substrate` sets **backdrop** (the default), **banner** or **off** (which also takes the skin off); `⟁ layers` swaps
bankML's layer for a DeltaVerse one or for the ground alone. ☀ keeps the console's light paper, with the lattice on it.

**It yields to the engine**, which runs on the same CPU. While the engine works, for this page or any other, the ground
stands still, and the layer draws 4 frames a second until the first token, then once per piece. A hidden page draws
nothing, and the ground rests after 21 seconds with nobody here. Measured on 2026-12-12 (Ryzen 3 3200U, a loaded
machine, headless Brave drawing in software, Bonsai-1.7B, 32 tokens, seven alternating rounds): mean decode 5.30
tokens/s with it and 5.43 with it off (medians 5.04 and 5.70), where single runs spread from 3.3 to 7.1. So no cost was
resolved, and one of a few per cent is not ruled out. Before it yielded, an animated ground cost about a third.

**It watches, and changes nothing.** The page's own `/api/ask` stream passes through it byte for byte, so cancelling an
answer still cancels the engine's ([`testing/test_substrate.mjs`](../testing/test_substrate.mjs)).

Look at it without an engine (the engine is simulated, and says so; a question containing `tamper` gets a false receipt):

```bash
node sAGI/substrate/server.js        # http://127.0.0.1:7876/
```

| path | what |
|---|---|
| [`sAGI/substrate/bankml.substrate`](../sAGI/substrate/bankml.substrate) | what is drawn, what it means, the defaults and the skin, as JSON |
| [`sAGI/substrate/bankml_substrate.js`](../sAGI/substrate/bankml_substrate.js) | the layer, the stream watcher and the boot |
| [`sAGI/substrate/bankml_skin.css`](../sAGI/substrate/bankml_skin.css) | the skin |
| [`sAGI/substrate/server.js`](../sAGI/substrate/server.js) | the preview |

The console serves it as `/substrate.js` and `/substrate.css`, built by [`sAGI/substrate.py`](../sAGI/substrate.py) from files that match their
pins. Its CSP allows no injected `<style>`, so the styles the menu and the adapter would inject are read out of them
into that stylesheet.

## Savante's pages

Savante's pages (interact on 7873, view on 7874) carry the DeltaVerse substrate, laid out as on
[deltaverse.pythai.net](https://deltaverse.pythai.net):

- **the ground** spells **SAVANTE** in the DeltaVerse's triangulated letters, always underneath. With the pointer on
  a letter, it says what the letter stands for in Savante (S: Savante's canon, signed records, sovereign on your
  machine). Since 2026-12-18; it spelled DELTAVERSE before. The letters come from `wordmark.js`, below;
- **one layer** above it is chosen from the same `⟁ layers` menu: **none (ground only)**, which is the
  default, then platonic lattice, prime horizon, triad genesis and half sweep;
- a second menu, `◳ substrate`, sets where it shows: **banner** (behind the page header, the default),
  **backdrop** (behind the whole page) or **off**.

Both menus emerge as the pointer approaches their dock (bottom-left and left). You can drag them to
another dock. The choices are kept in the browser (`localStorage`, key `bankml_substrate`).

### What it shows

The ground takes bankML's activity as its four frequency bands:

| band | what it hears |
|---|---|
| bass | the question: swells when a prompt is sent, and holds until the first token arrives |
| low-mid | the decode: characters per second arriving in the chat |
| high-mid | Savante's voice: the level of `window.bkAnalyser` while she speaks |
| treble | the receipt: a flash when an answer's receipt line arrives |

The token rate also sets `dv:pace`, from 0.7 when idle to 1.9 while streaming, and the ground and half-sweep
follow it. If a receipt's `answer sha256` does **not** match the text received (`≠ received!`), the
substrate raises an **alarm**: shimmer, a long pulse and a red edge for six seconds. On the view page, a
release gate in progress reads as a long prefill, and a `bankml serve` that stops verifying raises the
alarm.

Savante's page needs no code to drive any of this. The adapter watches `#bk-chat` for user messages,
for growth of the last answer, and for the receipt line. A page that knows more can call
`bkSubstrate.signal('prompt' | 'tokens' {n} | 'receipt' {ok} | 'state' {running, serve})`.

## The files, and the rule

| path | what |
|---|---|
| `sAGI/substrate/vendor/*.js` | DeltaVerse files copied byte for byte (MIT, `vendor/LICENSE-DeltaVerse`) |
| [`sAGI/substrate/SUBSTRATE.json`](../sAGI/substrate/SUBSTRATE.json) | the pins: each file's git blob sha and sha256 at the DeltaVerse commit; the ground and layers |
| [`sAGI/substrate/savante_substrate.js`](../sAGI/substrate/savante_substrate.js) | the adapter, `bkSubstrate` (ours, `MIT OR Apache-2.0`) |
| [`sAGI/substrate/wordmark.js`](../sAGI/substrate/wordmark.js) | bankML's copy of DeltaVerse's ground (MIT), with the letterforms DeltaVerse lacks (N, M, and b a n k in lower case), so it can spell SAVANTE and bankML. Ours, in this repository's history like the adapter, so not pinned; the same bytes as the Space's [`hf/space/deltaverse-substrate.js`](../hf/space/deltaverse-substrate.js) (`testing/test_ui.py` checks) |
| [`sAGI/substrate.py`](../sAGI/substrate.py) | checks every pin, builds the bundle; `load_js()` for Gradio, `bundle()` for view's `/substrate.js`; `bundle(SAVANTE)` swaps the ground for `wordmark.js` spelling SAVANTE, with each letter's meanings. The console's bundle keeps DeltaVerse's pinned ground |

The pin rule is the same as the model pin: **a vendored file that does not match its pin is left out of
the bundle, and its layer is not offered.** `python3 sAGI/substrate.py` lists each file's result, and
[`testing/test_ui.py`](../testing/test_ui.py) checks the pins, the `none` default, the route and a tampered copy.

Gradio 3 serves no page scripts of ours, so the bundle travels inside a `demo.load(_js=…)` function, the
same way the DreamKnob bundle does. That is a single line in `build()`. The view page serves it from a
fixed route (`/substrate.js`, `script-src 'self'`).

## Updating from the DeltaVerse

The vendored files are exported from the DeltaVerse repository, never edited here:

```bash
cd ~/DeltaVerse
node scripts/export-bankml-substrate.mjs           # writes sAGI/substrate/ from DeltaVerse HEAD (committed files only)
node scripts/export-bankml-substrate.mjs --check   # stale?
```

The export follows the landing page's chooser. A layer added there gets added to the exporter's `LAYERS`
list, so the two stay alike.
