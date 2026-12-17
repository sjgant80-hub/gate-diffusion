// headless.mjs — drive this page in a headless Chrome on this machine, so a long run is never slowed by a hidden or
// background tab. A throwaway profile under the system temp folder, 127.0.0.1 only, the DevTools protocol over the
// WebSocket that Node has built in. Nothing is installed.
//   node scripts/headless.mjs probe                     does the page get WebGPU here?
//   node scripts/headless.mjs eval "<js>" [url]          evaluate an expression in the page (awaited) and print the result
//   node scripts/headless.mjs seal                       run the whole sealed protocol (page opened with ?seal=1, served by
//                                                        scripts/record-serve.mjs, which writes data/run.json and the models)
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const CHROME = ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find((p) => existsSync(p));
const [, , mode = 'probe', expr = '', urlArg] = process.argv;
const PORT = 9341, URL0 = urlArg || (mode === 'seal' ? 'http://127.0.0.1:8818/?seal=1' : 'http://127.0.0.1:8818/');
if (!CHROME) { console.error('no Chrome found'); process.exit(2); }
const profile = mkdtempSync(join(tmpdir(), 'gd-headless-'));
const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, '--remote-debugging-address=127.0.0.1', `--user-data-dir=${profile}`, '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let target = null;
for (let k = 0; k < 60 && !target; k++) { await sleep(500); try { const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); target = list.find((t) => t.type === 'page'); } catch { /* not up yet */ } }
if (!target) { chrome.kill(); console.error('Chrome did not open its debugging port'); process.exit(2); }
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener('open', r, { once: true }));
let id = 0; const waiting = new Map();
ws.addEventListener('message', (ev) => { const m = JSON.parse(ev.data); if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); } else if (m.method === 'Runtime.consoleAPICalled') console.log('[page]', m.params.args.map((a) => a.value ?? a.description).join(' ')); });
const send = (method, params = {}) => new Promise((r) => { const n = ++id; waiting.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
const evaluate = async (expression) => { const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.result && r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text); return r.result && r.result.result && r.result.result.value; };
const done = (code) => { try { ws.close(); } catch { /* closing */ } chrome.kill(); setTimeout(() => { try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may still hold it */ } process.exit(code); }, 1500); };
try {
  await send('Runtime.enable');
  await send('Page.navigate', { url: URL0 });
  for (let k = 0; k < 120; k++) { await sleep(500); if (await evaluate('!!(window.__build && window.__build.ready)').catch(() => false)) break; }
  await evaluate('window.__build.ready');
  if (mode === 'probe') console.log(JSON.stringify(await evaluate(`(async () => { const a = navigator.gpu ? await navigator.gpu.requestAdapter() : null; await window.__build.ready; return { gpu: !!navigator.gpu, adapter: !!a, info: a && a.info ? { vendor: a.info.vendor, arch: a.info.architecture, desc: a.info.description } : null, backend: window.__build.S.be && window.__build.S.be.name, out: document.getElementById('raceOut').textContent }; })()`)));
  else if (mode === 'eval') console.log(JSON.stringify(await evaluate(expr)));
  else if (mode === 'seal') {
    await evaluate(`(async () => { const S = window.__build.S; for (let k = 0; k < 200 && !S.be; k++) await new Promise((r) => setTimeout(r, 100)); return S.be && S.be.name; })()`);
    console.log('backend:', await evaluate('window.__build.S.be && window.__build.S.be.name'));
    const t0 = Date.now();
    const timer = setInterval(async () => { try { console.log(`[${((Date.now() - t0) / 1000).toFixed(0)} s]`, await evaluate("document.getElementById('rejudgeOut').textContent")); } catch { /* busy */ } }, 60000);
    await evaluate('window.__build.rerun()');
    clearInterval(timer);
    console.log('done:', await evaluate("document.getElementById('rejudgeOut').textContent"));
  }
  done(0);
} catch (e) { console.error(String(e && e.message || e)); done(1); }
