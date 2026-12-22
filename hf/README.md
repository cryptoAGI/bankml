# bankML on Hugging Face

The files of [PYTHAI/bankml](https://huggingface.co/spaces/PYTHAI/bankml), kept here as their source of record.

| file | in the Space | what it is |
|---|---|---|
| `space/index.html` | `index.html` | the page: the DELTAVERSE banner, who speaks (bankML or Savante), who answers as four tabs over the conversation, the browseML consent card, the not-found card, the activity line, this computer's controls and diagnostics, the FAQ and Logs tabs; a meta CSP limits `connect-src` to the page, Hugging Face, jsdelivr (the Gradio client), the Savante persona on GitHub and 127.0.0.1/localhost |
| `space/bankml-chat.js` | `bankml-chat.js` | the engine of the ultimate input field, four tabs: *bankML · free CPU* (the default: Bonsai on Hugging Face's free CPU through the Space Gregory-L/mindXhfgradio, asked as PYTHAI/savante asks it — llama.cpp, not bankML's engine, no receipt, said on every answer; a `/bankml` endpoint with a receipt is used and checked when the Space offers one), *browseML* (bankML in this browser, after the visitor's click on the consent card), *your own bankML* (`bankml serve` started with `./install.sh --space`; when it does not answer, a card with browseML now, the install steps for this device, and Hugging Face), or *Hugging Face* (labelled not bankML, no receipt, your quota); receipts checked in the page; the activity line and each answer's timing record |
| `space/browseml-fetch.js` | the same | browseML's model download under the visitor's control: progress, MB/s, time left, pause (kept in the tab's memory), cancel (nothing kept); what browseML keeps, persistent storage, clearing it |
| `space/bankml-creds.js`, `bankml-creds-LICENSE.txt` | the same | **GPL-3.0-only**: the credential module — Hugging Face sign-in (OAuth, PKCE), the token kept in the tab by default and on the device only when chosen, the optional pasted token, the "your credentials" panel, and the only function that sends the token (to huggingface.co and router.huggingface.co only). A copy of ultimate-bankml-ui's `dist-creds/bankml-creds.js` (source `src/creds/`); the page's core reaches it only through `window.bankmlCreds` and works without it. `testing/creds_split.py` proves no core file carries token code |
| `space/browseml*.js`, `space/browseML/*.FORK.json` | the same | browseML: the engine in WebAssembly, its WASI, its worker and threads, the model's pin ([browseML/README.md](../browseML/README.md)) |
| `space/browseml.wasm`, `browseml-mt.wasm`, `browseml-mt-relaxed.wasm` | the same | built by `tools/browseml.sh`, not committed |
| `space/space-dashboard.js` | the same | this computer's controls (threads, context with its RAM estimate, answer length, lean or full prompt), disk and cache (what browseML keeps, persistent storage and the request to keep it, remove after this session, clear with an in-page confirmation) and diagnostics (speed, memory, storage, what to change; with your own bankML also its energy per token read and written, watts, speed, memory, the graphics card's part of the last answer and the kernel that ran, from `/bankml/usage` and `/bankml/metrics`); T mode's `diag` |
| `space/uif-space.js`, `uif-space.css` | the same | the ultimate input field (MIT), built from ultimate-bankml-ui `bankml-uif` (`vite.space.config.ts`, branch `space-0493`, commit 5b9748e: `space-047` with the console's Send rule, the field docked at the bottom from the first visit, a dot for who answers, the typing line centred): answers shown as they read (code blocks, lists, bold; built from text, never HTML) with Copy and Ask again, one delivery line that opens for the details, a line under the typing (its length, the last wait), a field that grows to its text; response windows that fill the screen and shrink back, close all, tile, cascade, the Responses menu; IME-safe Enter, voice input where the browser has it, `/` or Ctrl/Cmd+K to the field; and for this page `askSpace` (the free CPU), the device checks and install steps, and `loadCreds` |
| `space/space-menu.js` | the same | the menu: Models (the landing), Ask (once a model is chosen), FAQ, Admin; this page's log |
| `space/space.css`, `space/space-ground.js` | the same | the page's styles; its background (DeltaVerse's ground and layers) |
| `space/browseml-gpu.js` | the same | the device's graphics card for browseML: what the browser gives of it, and the test behind Admin's "Test the card" and T mode's `gpu check`: bankML's 1-bit kernel on the card (`browseml-q1.js`) against the CPU kernel's bits, 608 results, through WebGPU where the browser offers it and WebGL 2 otherwise. This module is the test; the card's share of the rows goes through the engine (next row) |
| `space/browseml-gpu-host.js`, `space/browseml-gpu-worker.js` | the same | the card inside the engine: the engine's `bankml_gpu_*` imports (bankML's `gpu/compute_webgpu.rs`) and the worker that holds the WebGPU device. bankML's own worker gives the card a share of each 1-bit matrix's rows only after its on-card oracle passes, and only where timing shows it faster. Needs threads (cross-origin isolation) and a WebGPU adapter; otherwise every import answers "no card" |
| `space/browseml-q1.js`, `space/browseml-q1-vectors.bin` | the same | the 1-bit kernel as a WebGPU shader and as a WebGL 2 shader, each with its on-card oracle (`verify`, `verifyGL`), and the CPU kernel's cases for them (`BANKML_Q1_VECTORS_SMALL=1 BANKML_Q1_VECTORS=hf/space/browseml-q1-vectors.bin cargo test --release q1_0_vectors_for_webgpu -- --ignored`; pinned by sha256 in `browseml-gpu.js`) |
| `sAGI/personas/bankml.context`, `savante.context` | the same | what each persona knows of its own repositories (`tools/context.py`) |
| `Dockerfile`, `start.sh` | `Dockerfile`, `hf/start.sh` | the live engine for when the Space has Docker hardware: `bankml serve --native` with the ternary Bonsai-8B and `sAGI/console.py --public` in front |

The Space is **static** because Hugging Face hosts Docker and Gradio Spaces on its free CPU only for paid plans (PRO for
a user, Team or Enterprise for an organisation; checked 2026-10-06). The Space's tree is this repository (`git
archive`), these files on top, and the README's front matter (`sdk: static`, `hf_oauth: true` with the
`inference-api` scope, and `custom_headers` — `cross-origin-opener-policy: same-origin`,
`cross-origin-embedder-policy: credentialless` — so browseML runs on threads).

The experimental edition, [PYTHAI/bankML-UIF](https://huggingface.co/spaces/PYTHAI/bankML-UIF) (the same input field in
the cypherpunk theme of cypherpunk4096), keeps its source in its own repository,
[cryptoAGI/bankML-UIF](https://github.com/cryptoAGI/bankML-UIF); both READMEs and this page's footer link it. The
thesis, read aloud: [Savante reads the bankML thesis](https://rage.pythai.net/savante-reads-the-bankml-thesis/).

Licences: the page's core is `MIT OR Apache-2.0` (the input field's bundle MIT); `bankml-creds.js` is `GPL-3.0-only`, in
its own file the core never imports — bankML's rule for code that makes, holds or checks a secret
([LICENSING.md](../LICENSING.md)). The page's footer says the same.
