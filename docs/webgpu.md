# WebGPU: a reference for bankML

What bankML relies on in WebGPU, where each rule comes from, and what was measured. The browser side is
`hf/space/browseml-gpu.js` (finding and testing a card), `hf/space/browseml-q1.js` (the 1-bit kernel as a shader) and
`hf/space/browseml-gpu-host.js` with `browseml-gpu-worker.js` (the engine's card); the engine side is
`bankML/gpu/compute_webgpu.rs` and `wgsl.rs` ([modules/gpu.md](modules/gpu.md#webgpu-browseml)).

Read on 2026-12-20. A statement marked *spec* or *MDN* is from the page linked under [Sources](#sources); one marked
*measured* is bankML's own, with its record. The specification is a Candidate Recommendation Draft and moves: check
the live page before quoting a clause.

## Finding a card, and using one, are two steps

| step | what is asked | settings that take part |
|---|---|---|
| **find** | `navigator.gpu`, then `requestAdapter()` with **no options**; WebGL's renderer string and whether WebGL 2 is there | **none** |
| **test** | bankML's 1-bit kernel on the card, every result against the CPU's | which card, where WebGPU is used |
| **use** | the engine's own adapter, its own test, its measured share | "let a card that passes compute its share", which card |

The rule: **a choice of settings is never used to detect a card.** `powerPreference` chooses between two cards on a
device that has two. It is a hint, and the specification says it must not decide whether an adapter is returned
(*spec*, adapter selection). So `detect()` passes nothing, and the Admin panel shows the choices only after a card
that can be used has been found.

## `navigator.gpu.requestAdapter(options)`

| option | kind | meaning | bankML |
|---|---|---|---|
| none | | the browser's default adapter (*MDN*: "usually good enough") | how a card is found |
| `powerPreference` | hint | `"low-power"` or `"high-performance"`, for a device with several cards; no default; undefined gives no hint | passed only when a card is tested or used |
| `forceFallbackAdapter` | requirement | a software adapter | never asked for: a software adapter is the processor, not a card |
| `featureLevel` | requirement | `"core"` (default) or `"compatibility"`, a restricted subset for older graphics APIs (OpenGL ES 3.1, Direct3D 11) | `"core"`; compatibility mode has not been tried |
| `xrCompatible` | requirement | for WebXR (*spec*; MDN does not list it) | not used |

It resolves to **`null`** when no adapter fits: the browser has none for this platform, the card or driver is
blocklisted, the GPU process failed, or the requested feature level is not supported. `navigator.gpu` being present
says only that the API exists, not that an adapter will be given.

Platform notes:
- **Windows:** Chrome uses the same adapter as the rest of the browser, so `powerPreference` has no effect (*Chrome*).
- **macOS with two cards:** without a preference, Chrome gives the discrete card on mains power (*MDN*).
- **Linux:** WebGPU in Chromium-family browsers is experimental. The adapter is `null` until
  `chrome://flags/#enable-unsafe-webgpu` and `#enable-vulkan` are on (*Chrome*). *Measured:* Brave 158 on the test
  machine has `navigator.gpu` and returns `null` for every option, `forceFallbackAdapter` included; started with
  `--enable-unsafe-webgpu --enable-features=Vulkan --use-vulkan=native --use-angle=vulkan` it gives the Radeon Vega 3
  through Dawn on RADV.
- `chrome://gpu` says which: "WebGPU: Hardware accelerated", "Software only", or disabled by the blocklist.

## What the adapter says of itself: `adapter.info`

| field | meaning | may be |
|---|---|---|
| `vendor` | the vendor's name | an empty string |
| `architecture` | the family of GPUs | an empty string |
| `device` | a vendor-specific identifier | an empty string |
| `description` | a human-readable line | an empty string |
| `isFallbackAdapter` | a software adapter | |
| `subgroupMinSize`, `subgroupMaxSize` | subgroup sizes | 4 and 128 where subgroups are not supported (*spec*) |

- A browser may leave the strings empty, or approximate them, for privacy (*spec*). bankML then says the card is not
  named. It never fills the gap with a guess.
- `isFallbackAdapter` is on `adapter.info`; the property on the adapter itself was removed (*MDN*). bankML reads the
  info's first.
- `requestAdapterInfo()` is the earlier, asynchronous form; bankML calls it only where `adapter.info` is missing.
- **WebGL is a second source of the name**, through `WEBGL_debug_renderer_info`. Brave answers with a generic value
  there for every user (*measured*: "Brave"), and Firefox's fingerprinting resistance with "Mozilla". Such a value is a
  browser's name, not a card's: `isBrowserName` recognises it and the panel says the name is hidden.
- `recognise` turns what is given into vendor, model and integrated, discrete or software, by the strings alone.

## What a card must have for bankML

| need | where it is read | why |
|---|---|---|
| an adapter that is not a fallback | `adapter.info.isFallbackAdapter` | a software adapter is the CPU drawing as a GPU |
| `maxBufferSize`, `maxStorageBufferBindingSize` ≥ the model's weights | `adapter.limits` | the weights sit in one storage buffer; the panel's "room for" row |
| a cross-origin-isolated page | `crossOriginIsolated` | the engine thread waits for the card with `Atomics.wait` on shared memory |
| `shader-f16` | `adapter.features` | reported, not required: the 1-bit kernel uses f32 |

Without WebGPU the kernel still runs for the **test**, as a WebGL 2 fragment shader (integer textures in, the
product's bits out). The engine gives a card a share of the rows through WebGPU only.

## The same bits: what WGSL does not promise

- **WGSL and GLSL have no way to forbid contraction.** A driver may fuse `a * b + c` into one instruction or not, and
  may rewrite an exact sequence into a shorter inexact one. The source is therefore no proof of the bits.
- bankML computes the fused multiply-add exactly (TwoSum, then round to odd; Boldo and Melquiond) and keeps each
  intermediate from the optimizer by an exclusive-or with a zero read from a uniform at run time (`kept`). Without
  that, 255 of 608 rows were one unit in the last place off on layer-shaped data (*measured*).
- Proof is by running it: `testing/webgpu/q1_oracle.sh`, 12,264 of 12,264 rows on the Radeon Vega 3 (Dawn on Vulkan)
  and on SwiftShader; the WebGL 2 twin, 12,264 of 12,264 on the Vega 3 ([oracles.md](oracles.md), 5i). Each visitor's
  card is tested on 608 rows by Admin's "Test the card", and the engine tests a card itself before giving it a row.
- `set` is a reserved word in WGSL.

## What was measured

Radeon Vega 3, Bonsai-1.7B, 3 threads, three alternating rounds
([record](../testing/partial/0.5.0-browse-card-share.txt), [PERFORMANCE.md](PERFORMANCE.md)): 12 of 12 answers
identical with the card off and on; speed and joules per token within the spread of the card off. **No gain on this
card.** No other card, browser or backend has been measured.

The card test's own energy, read at the processor's counter while its kernel ran in a loop
([record](../testing/partial/0.5.1-card-test-joules.txt)): 2.72–3.57 W through WebGL 2 and 2.62–3.96 W through WebGPU,
against 1.64–2.25 W idle, whole chip; 64–89 and 51–82 µJ a row; 0 rows differing. Carried to one token that is 29–51 J,
many times the CPU's 1.79–1.87 J, because the test sends the weights with every product. A page cannot read this
counter: the figures are the test machine's, not a visitor's.

## Not tried

Compatibility mode; Direct3D and Metal backends; Firefox and Safari; a phone; a discrete card in a browser; the
ternary kernel in WGSL.

## Sources

- [WebGPU, W3C Candidate Recommendation Draft](https://www.w3.org/TR/webgpu/) (16 November 2026): adapter selection, `GPUAdapterInfo`
- [MDN: `GPU.requestAdapter()`](https://developer.mozilla.org/en-US/docs/Web/API/GPU/requestAdapter)
- [MDN: `GPUAdapterInfo`](https://developer.mozilla.org/en-US/docs/Web/API/GPUAdapterInfo)
- [MDN: `GPUAdapter`](https://developer.mozilla.org/en-US/docs/Web/API/GPUAdapter)
- [Chrome: WebGPU troubleshooting tips](https://developer.chrome.com/docs/web-platform/webgpu/troubleshooting-tips)
- [Brave: protections against GPU fingerprinting](https://brave.com/privacy-updates/38-webgl-webgpu-fingerprinting-protections)
