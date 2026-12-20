// SPDX-License-Identifier: MIT OR Apache-2.0
// Opens the oracle page in a browser started with --remote-debugging-port and prints what its window.result promise
// gives, with the browser's own account of its graphics card (SystemInfo). Exit 0 only if every row was bit-exact. Node 22 or newer, no packages.
// usage: node cdp.mjs PORT URL [seconds]
const [port, url, seconds = "600"] = process.argv.slice(2);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let ver = null;
for (let i = 0; i < 60 && !ver; i++) { try { ver = await (await fetch(`http://127.0.0.1:${port}/json/version`)).json(); } catch { await sleep(500); } }
if (!ver) { console.error(`no browser answers on port ${port}`); process.exit(2); }
function session(wsUrl) {
  const ws = new WebSocket(wsUrl), waiting = new Map();
  let id = 0;
  ws.onmessage = (m) => { const d = JSON.parse(m.data); if (d.id && waiting.has(d.id)) { waiting.get(d.id)(d); waiting.delete(d.id); } };
  return new Promise((ready) => { ws.onopen = () => ready({ send: (method, params = {}) => new Promise((r) => { waiting.set(++id, r); ws.send(JSON.stringify({ id, method, params })); }), close: () => ws.close() }); });
}
const browser = await session(ver.webSocketDebuggerUrl);
const sys = (await browser.send("SystemInfo.getInfo")).result || {};
const gpu = ((sys.gpu || {}).devices || []).map((d) => ({ vendor: d.vendorString, device: d.deviceString, driver: `${d.driverVendor} ${d.driverVersion}`.trim() }));
const tab = await (await fetch(`http://127.0.0.1:${port}/json/new?${encodeURIComponent(url)}`, { method: "PUT" })).json();
const page = await session(tab.webSocketDebuggerUrl);
await sleep(1500);
const r = await Promise.race([page.send("Runtime.evaluate", { expression: "window.result", awaitPromise: true, returnByValue: true }), sleep(+seconds * 1000).then(() => null)]);
const value = !r ? { error: `no result in ${seconds} s` } : r.result.exceptionDetails ? { error: r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text } : r.result.result.value;
console.log("browser:", ver.Browser);
console.log("graphics, as the browser reports it:", gpu.map((g) => `${g.vendor} ${g.device} (${g.driver})`).join("; ") || "none");
if (value.error) console.log("ERROR:", value.error);
else {
  const c = value.card;
  console.log("WebGPU adapter:", [c.vendor, c.architecture, c.device, c.description].filter(Boolean).join(" ") || "not named to the page", c.software ? "· software renderer" : "· hardware");
  console.log("vectors:", value.vectors.bytes, "bytes, sha256", value.vectors.sha256);
  for (const l of value.lines) console.log(l);
  console.log(`${value.rows - value.differing} of ${value.rows} rows bit-exact:`, value.ok ? "PASS" : "FAIL, first: " + JSON.stringify(value.first));
}
await fetch(`http://127.0.0.1:${port}/json/close/${tab.id}`).catch(() => {});
process.exit(value && value.ok ? 0 : 1);
