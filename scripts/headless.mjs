// headless.mjs — drive this page in a headless Chrome on this machine, so a long run is never slowed by a hidden or
// background tab. A throwaway profile under the system temp folder, 127.0.0.1 only, the DevTools protocol over the
// WebSocket that Node has built in. Nothing is installed.
//   node scripts/headless.mjs probe                 does the page get WebGPU here?
//   node scripts/headless.mjs eval "<js>" [url]      evaluate an expression in the page (awaited) and print the result
//   node scripts/headless.mjs units                  THE SEALED RUN, unit by unit: each of the protocol's units (every
//                                                    preset on every seed, then each stranger set) runs in a FRESH
//                                                    headless Chrome and is written as it finishes (data/run-units/);
//                                                    a unit that hangs past its timeout is run once more in a new browser
//                                                    (the attempt is recorded); then data/run.json is assembled in the
//                                                    protocol's order. Units already on file are kept.
// Served by scripts/record-serve.mjs on 127.0.0.1:8818.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PROTOCOL } from '../src/protocol.mjs';

const CHROME = ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find((p) => existsSync(p));
const [, , mode = 'probe', expr = '', urlArg] = process.argv;
const BASE = 'http://127.0.0.1:8818/', PORT = 9341, UNIT_TIMEOUT = 45 * 60 * 1000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (!CHROME) { console.error('no Chrome found'); process.exit(2); }

async function launch(url) {
  const profile = mkdtempSync(join(tmpdir(), 'gd-headless-'));
  const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, '--remote-debugging-address=127.0.0.1', `--user-data-dir=${profile}`, '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' });
  let target = null;
  for (let k = 0; k < 60 && !target; k++) { await sleep(500); try { const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); target = list.find((t) => t.type === 'page'); } catch { /* not up yet */ } }
  if (!target) { chrome.kill(); throw new Error('Chrome did not open its debugging port'); }
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((r) => ws.addEventListener('open', r, { once: true }));
  let id = 0; const waiting = new Map();
  ws.addEventListener('message', (ev) => { const m = JSON.parse(ev.data); if (m.id && waiting.has(m.id)) { waiting.get(m.id)(m); waiting.delete(m.id); } });
  const send = (method, params = {}) => new Promise((r) => { const n = ++id; waiting.set(n, r); ws.send(JSON.stringify({ id: n, method, params })); });
  const evaluate = async (expression) => { const r = await send('Runtime.evaluate', { expression, awaitPromise: true, returnByValue: true }); if (r.result && r.result.exceptionDetails) throw new Error(r.result.exceptionDetails.exception?.description || r.result.exceptionDetails.text); return r.result && r.result.result && r.result.result.value; };
  const close = async () => { try { ws.close(); } catch { /* closing */ } chrome.kill('SIGKILL'); await sleep(1500); try { rmSync(profile, { recursive: true, force: true }); } catch { /* Chrome may still hold it */ } };
  await send('Runtime.enable'); await send('Page.navigate', { url });
  for (let k = 0; k < 120; k++) { await sleep(500); if (await evaluate('!!(window.__build && window.__build.ready)').catch(() => false)) break; }
  await evaluate('window.__build.ready');
  await evaluate(`(async () => { const S = window.__build.S; for (let k = 0; k < 200 && !S.be; k++) await new Promise((r) => setTimeout(r, 100)); return S.be && S.be.name; })()`);
  return { evaluate, close };
}
const withTimeout = (p, ms) => Promise.race([p, sleep(ms).then(() => { throw new Error(`no answer in ${Math.round(ms / 60000)} min`); })]);

if (mode === 'units') {
  const keys = [...PROTOCOL.presets.flatMap((id) => PROTOCOL.seeds.map((s) => `preset_${id}_${s}`)), 'stranger_invoice', 'stranger_recipe', 'stranger_sql'];
  const file = (k) => `data/run-units/${k}.json`, t0 = Date.now();
  for (const key of keys) {
    if (existsSync(file(key))) { console.log(`${key}: on file`); continue; }
    let done = false;
    for (let attempt = 1; attempt <= 2 && !done; attempt++) {
      const t = Date.now(); let b = null;
      try {
        b = await launch(BASE + '?seal=1');
        const backend = await b.evaluate('window.__build.S.be && window.__build.S.be.name');
        console.log(`${key}: attempt ${attempt} on ${backend}…`);
        const out = await withTimeout(b.evaluate(`window.__build.sealUnit(${JSON.stringify(key)})`), UNIT_TIMEOUT);
        const u = JSON.parse(readFileSync(file(key), 'utf8')); u.attempts = attempt; u.unitSeconds = Math.round((Date.now() - t) / 1000);
        writeFileSync(file(key), JSON.stringify(u, null, 1) + '\n');
        console.log(`${key}: ${out} in ${u.unitSeconds} s`); done = true;
      } catch (e) { console.log(`${key}: attempt ${attempt} stopped: ${String(e && e.message || e)}`); }
      if (b) await b.close();
    }
    if (!done) {
      const [kind, a, s] = key.split('_'), err = 'the unit did not finish in two attempts';
      writeFileSync(file(key), JSON.stringify(kind === 'preset' ? { id: a, seed: Number(s), error: err, attempts: 2 } : { name: a, error: err, attempts: 2 }, null, 1) + '\n');
    }
  }
  const units = keys.map((k) => JSON.parse(readFileSync(file(k), 'utf8')));
  const run = { v: 'gate-diffusion-run/1', protocol: PROTOCOL, backend: units.find((u) => u.backend)?.backend || null, driver: 'unit by unit, a fresh headless Chrome per unit (scripts/headless.mjs units)', presets: units.slice(0, keys.length - 3), strangers: units.slice(keys.length - 3), seconds: Math.round(units.reduce((a, u) => a + (u.unitSeconds || 0), 0)), madeAt: new Date().toISOString() };
  writeFileSync('data/run.json', JSON.stringify(run, null, 1) + '\n');
  console.log(`data/run.json assembled: ${units.length} units, ${((Date.now() - t0) / 60000).toFixed(0)} min this session`);
  process.exit(0);
}

const b = await launch(urlArg || BASE);
try {
  if (mode === 'probe') console.log(JSON.stringify(await b.evaluate(`(async () => { const a = navigator.gpu ? await navigator.gpu.requestAdapter() : null; return { gpu: !!navigator.gpu, adapter: !!a, info: a && a.info ? { vendor: a.info.vendor, arch: a.info.architecture } : null, backend: window.__build.S.be && window.__build.S.be.name }; })()`)));
  else if (mode === 'eval') console.log(JSON.stringify(await b.evaluate(expr)));
  await b.close(); process.exit(0);
} catch (e) { console.error(String(e && e.message || e)); await b.close(); process.exit(1); }
