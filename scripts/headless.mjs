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
//   node scripts/headless.mjs units2                 ROUND 2's sealed run, the same way: the real presets on every seed,
//                                                    the round-2 stranger sets, the tiny-pool ablation, round 1's frozen
//                                                    presets (data/run2-units/ → data/run2.json). Before each unit the
//                                                    machine's CPU load is sampled (5 readings over 10 s): when it is quiet
//                                                    (≤ PROTOCOL2.quietLoad %) a timed real unit runs, otherwise an untimed
//                                                    one; the load each unit started under is written into its record.
// Served by scripts/record-serve.mjs on 127.0.0.1:8818.
import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, existsSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { PROTOCOL } from '../src/protocol.mjs';
import { PROTOCOL2 } from '../src/protocol2.mjs';
import { execFileSync } from 'node:child_process';

const CHROME = ['C:/Program Files/Google/Chrome/Application/chrome.exe', '/usr/bin/google-chrome', '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome'].find((p) => existsSync(p));
const [, , mode = 'probe', expr = '', urlArg] = process.argv;
const BASE = `http://127.0.0.1:${process.env.GD_PORT || 8818}/`, PORT = Number(process.env.GD_DEBUG_PORT || 9341), UNIT_TIMEOUT = 45 * 60 * 1000;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
if (!CHROME) { console.error('no Chrome found'); process.exit(2); }

async function launch(url) {
  const profile = mkdtempSync(join(tmpdir(), 'gd-headless-'));
  const chrome = spawn(CHROME, ['--headless=new', `--remote-debugging-port=${PORT}`, '--remote-debugging-address=127.0.0.1', `--user-data-dir=${profile}`, '--enable-unsafe-webgpu', '--enable-features=Vulkan', '--disable-background-timer-throttling', '--disable-renderer-backgrounding', '--disable-backgrounding-occluded-windows', '--no-first-run', '--no-default-browser-check', 'about:blank'], { stdio: 'ignore' });
  let target = null;
  for (let k = 0; k < 240 && !target; k++) { await sleep(500); try { const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json(); target = list.find((t) => t.type === 'page'); } catch { /* not up yet */ } }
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

// the machine's CPU load now: the mean of 5 readings over about 10 s (Windows: the processor's LoadPercentage)
function loadNow() {
  const xs = [];
  for (let k = 0; k < 5; k++) { try { xs.push(Number(execFileSync('powershell', ['-NoProfile', '-Command', '(Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average'], { encoding: 'utf8' }).trim())); } catch { /* skip a reading */ } }
  return xs.length ? Math.round(xs.reduce((a, x) => a + x, 0) / xs.length) : null;
}
async function quiet(limit, maxMin) {
  const t0 = Date.now(); let l = loadNow();
  while ((l === null || l > limit) && Date.now() - t0 < maxMin * 60000) { console.log(`  machine at ${l}% CPU: waiting for ≤ ${limit}%`); await sleep(30000); l = loadNow(); }
  return { before: l, waitedSeconds: Math.round((Date.now() - t0) / 1000) };
}
if (mode === 'units2') {
  const P = PROTOCOL2, only = expr ? expr.split(',') : null;
  const keys = [...P.presets.flatMap((id) => P.seeds.map((s) => `real_${id}_${s}`)), ...P.strangers.map((n) => `stranger2_${n}`), ...P.presets.map((id) => `tiny_${id}`), ...P.frozen.presets.flatMap((id) => P.frozen.seeds.map((s) => `frozen_${id}_${s}`))];
  // the untimed units first; the timed real units last, each waiting (up to QUIET_WAIT_MIN, default 6 h) for a quiet machine
  const order = [...keys.filter((k) => !k.startsWith('real_')), ...keys.filter((k) => k.startsWith('real_'))], WAIT = Number(process.env.QUIET_WAIT_MIN || 360);
  const file = (k) => `data/run2-units/${k}.json`, t0 = Date.now();
  // the scheduler: while the machine is quiet, a timed real unit; while it is not, an untimed unit; with only timed units
  // left and a loud machine, wait (up to WAIT minutes, then run and record the load as it was)
  const pending = order.filter((k) => (!only || only.includes(k)) && !existsSync(file(k)));
  for (const k of order) if (existsSync(file(k)) && (!only || only.includes(k))) console.log(`${k}: on file`);
  let waitedSince = Date.now();
  while (pending.length) {
    const l = loadNow(), quietNow = l !== null && l <= P.quietLoad;
    let key = quietNow ? pending.find((k) => k.startsWith('real_')) || pending[0] : pending.find((k) => !k.startsWith('real_'));
    if (!key) {
      if (Date.now() - waitedSince < WAIT * 60000) { console.log(`  machine at ${l}% CPU: waiting for ≤ ${P.quietLoad}% to run a timed unit`); await sleep(30000); continue; }
      key = pending[0];
    }
    waitedSince = Date.now();
    pending.splice(pending.indexOf(key), 1);
    let done = false;
    for (let attempt = 1; attempt <= 2 && !done; attempt++) {
      const load = { before: attempt === 1 ? l : loadNow(), waitedSeconds: 0 }, t = Date.now(); let b = null;
      try {
        b = await launch(BASE + '?seal=1');
        const be = await b.evaluate('JSON.stringify({ name: window.__build.S.be && window.__build.S.be.name, draw: window.__build.S.be && window.__build.S.be.drawCheck })');
        console.log(`${key}: attempt ${attempt} on ${be}, load ${load.before}%…`);
        const out = await withTimeout(b.evaluate(`window.__build.sealUnit2(${JSON.stringify(key)})`), UNIT_TIMEOUT);
        const u = JSON.parse(readFileSync(file(key), 'utf8')); u.attempts = attempt; u.unitSeconds = Math.round((Date.now() - t) / 1000); u.load = { ...load, after: loadNow() };
        writeFileSync(file(key), JSON.stringify(u, null, 1) + '\n');
        console.log(`${key}: ${out} in ${u.unitSeconds} s (load after ${u.load.after}%)`); done = true;
      } catch (e) { console.log(`${key}: attempt ${attempt} stopped: ${String(e && e.message || e)}`); }
      if (b) await b.close();
    }
    if (!done) { const [kind, a, s] = key.split('_'), err = 'the unit did not finish in two attempts'; writeFileSync(file(key), JSON.stringify(kind === 'stranger2' ? { name: a, error: err, attempts: 2 } : { id: a, seed: Number(s) || P.tinySeed, error: err, attempts: 2 }, null, 1) + '\n'); }
  }
  if (only) process.exit(0);
  const read = (k) => JSON.parse(readFileSync(file(k), 'utf8')), group = (pre) => keys.filter((k) => k.startsWith(pre)).map(read);
  const all = keys.map(read);
  const run = { v: 'gate-diffusion-run/2', protocol: P, backend: all.find((u) => u.backend)?.backend || null, drawCheck: all.find((u) => u.drawCheck)?.drawCheck || null, driver: 'unit by unit, a fresh headless Chrome per unit (scripts/headless.mjs units2); CPU load sampled before each unit, timed units wait for a quiet machine', presets: group('real_'), strangers: group('stranger2_'), tiny: group('tiny_'), frozen: group('frozen_'), seconds: Math.round(all.reduce((a, u) => a + (u.unitSeconds || 0), 0)), madeAt: new Date().toISOString() };
  writeFileSync('data/run2.json', JSON.stringify(run, null, 1) + '\n');
  console.log(`data/run2.json assembled: ${all.length} units, ${((Date.now() - t0) / 60000).toFixed(0)} min this session`);
  process.exit(0);
}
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
