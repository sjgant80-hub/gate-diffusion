// app.js — the page. The kernels above it are this build's gated code, inlined byte for byte; the house kit draws.
// The race, the trainer and the export all call those kernels and nothing else. Every number in the receipts and the claim
// stack is worked out here from data/run.json by src/claims.mjs; with no run, it says "sealing now".
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const getJSON = async (p) => { try { const r = await fetch(p); return r.ok ? await r.json() : null; } catch { return null; } };
const LIVE = typeof requestAnimationFrame === 'function' && typeof document.createElement === 'function' && !!document.body;
const now = () => (typeof performance !== 'undefined' ? performance.now() : Date.now());
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const SEALING = '<span class="tag gd">sealing now</span>';
const S = { run: null, run2: null, verdicts: [], verdicts1: [], crystal: null, be: null, specs: {}, models: {}, corpora: {}, mine: null, minted: [], stop: false, busy: false };
const pct = (x) => (typeof x === 'number' ? `${(100 * x).toFixed(1)}%` : '—');
const f2 = (x) => (typeof x === 'number' ? x.toFixed(2) : '—');

// ---- the sealed record: receipts, the claim stack, the per-preset table (baked into the HTML too) ----------------------
function render() {
  // round 2 leads (real corpora, the GPU draw); round 1's record stays on the page, below
  const r2 = S.run2 && Array.isArray(S.run2.presets) && S.run2.presets.length ? S.run2 : null;
  S.verdicts = r2 ? CLAIMS2.verdicts2(r2) : CLAIMS.verdicts(S.run); S.verdicts1 = CLAIMS.verdicts(S.run);
  const rc = r2 ? CLAIMS2.receipts2(r2) : CLAIMS.receipts(S.run), src = r2 ? 'data/run2.json' : 'data/run.json';
  $('receipts').innerHTML = rc.length ? rc.map((r, i) => `<div class="stat reveal"><div class="n"><span class="${i === 0 ? 'bad' : 'was'}">${esc(r.was)}</span><span class="arrow">→</span><span class="now">${esc(String(r.now).replace(/^\+-/, '−'))}</span></div><div class="lab">${esc(r.label)}</div><a class="src" href="${src}">receipt: the recorded run ↗</a></div>`).join('') : `<div class="stat reveal"><div class="n"><span class="wait">—</span></div><div class="lab">Round 2's sealed run. ${SEALING}</div></div>`;
  const stack = (vs) => vs.map((v) => `<div class="srow ${v.pass === false ? 'red' : v.pass === null ? 'gold' : ''}"><div class="d">${v.id}</div><div class="nm"><b>${esc(v.name)}</b><span>${esc(v.result)}</span>${v.pass === true ? '<span class="tag cy">pass</span>' : v.pass === false ? '<span class="tag rd">fail · kept</span>' : SEALING}</div></div>`).join('');
  $('claimStack').innerHTML = stack(S.verdicts);
  $('claimStack1').innerHTML = stack(S.verdicts1);
  $('perPreset').innerHTML = r2 ? table2(r2) : `<p class="dim">Round 2, every real preset on every seed, in one table: ${SEALING}</p>`;
  $('perPreset1').innerHTML = table(S.run);
  $('ablation').innerHTML = ablationHtml(r2);
  $('trace').innerHTML = traceHtml(r2, S.run);
  binds(r2);
  const n = (vs, p) => vs.filter((v) => v.pass === p).length;
  $('facet').innerHTML = r2 ? `Round 2: ${n(S.verdicts, true)} claims passed · ${n(S.verdicts, false)} failed and kept · point at a face` : 'Round 2 sealing now · the gold faces are its claims';
  const faces = [...S.verdicts, ...S.verdicts1];
  if (S.crystal) S.crystal.setFaces(Array.from({ length: 32 }, (_, i) => (faces[i] ? (faces[i].pass === true ? 1 : faces[i].pass === false ? 3 : 2) : 0)));
}
const NAMES = { npm: 'package.json (npm)', pyproject: 'pyproject.toml (PyPI)', compose: 'compose service', js: 'JavaScript function', package: 'package.json', service: 'service config', code: 'JS function', dotcube: 'dot-cube block' };
const okc = (x, bar) => (typeof x === 'number' && x >= bar ? 'pass' : 'fail');
// round 2: the real presets over three sealed seeds, then the round-2 stranger sets
function table2(run) {
  const s = CLAIMS2.summary2(run);
  const rows = Object.entries(s.byPreset).map(([k, b]) => {
    const ps = run.presets.filter((p) => p.id === k && !p.error), sum = (f) => ps.reduce((a, p) => a + f(p), 0);
    return `<tr><th scope="row">${esc(NAMES[k] || k)}</th><td>${ps[0] ? ps[0].L : '—'}</td><td>${ps[0] ? ps[0].trained.toLocaleString() : '—'}</td><td class="${okc(b.speedup, 4)}">${f2(b.speedup)}×</td><td>${f2(b.speedupCpu)}×</td><td>${(b.dF / b.seeds).toFixed(0)} vs ${(b.arF / b.seeds).toFixed(0)}</td><td class="fail">${b.netValid}/${b.netN}</td><td class="pass">${sum((p) => p.diffusion.valid + p.diffusionCpu.valid + p.autoregressive.valid + p.gateOnly.valid)}/${sum((p) => p.diffusion.n + p.diffusionCpu.n + p.autoregressive.n + p.gateOnly.n)}</td><td class="${okc(b.lift, 0.2)}">${f2(b.ruleModel)} vs ${f2(b.ruleGate)} <span class="dim">(real ${f2(b.ruleData)})</span></td><td>×${f2(b.heldRatio)}</td><td>${pct(b.novelty)}</td></tr>`;
  });
  const st = (run.strangers || []).map((x) => x.error ? `<tr><th scope="row">${esc(x.name)}</th><td colspan="10" class="fail">${esc(x.error)}</td></tr>` : `<tr><th scope="row">stranger · ${esc(x.name)}${x.inferred ? ' (no schema)' : ''}</th><td>${x.L}</td><td>${x.examples - 100}</td><td colspan="3">${x.train.seconds} s · ${x.train.steps} steps</td><td>—</td><td class="${x.diffusion.valid === x.diffusion.n ? 'pass' : 'fail'}">${x.diffusion.valid}/${x.diffusion.n}</td><td>—</td><td class="${x.heldOut.model / x.heldOut.uniform <= 0.75 ? 'pass' : 'fail'}">×${f2(x.heldOut.model / x.heldOut.uniform)}</td><td>${x.diffusion.novel}/${x.diffusion.n}</td></tr>`);
  return `<div class="tablewrap"><table><caption>Round 2: every real preset over 3 sealed seeds, then the 3 round-2 stranger sets · ${esc(run.backend)} · CPU load ≤ ${esc(s.maxLoad)}% before every timed unit</caption><thead><tr><th scope="col">Schema</th><th scope="col">Cells</th><th scope="col">Trained on (real)</th><th scope="col">Speed-up, GPU draw</th><th scope="col">Speed-up, CPU draw</th><th scope="col">Network calls</th><th scope="col">Network alone valid</th><th scope="col">Gated valid</th><th scope="col">Regularities: model vs gate alone</th><th scope="col">Held-out loss vs gate alone</th><th scope="col">New</th></tr></thead><tbody>${rows.join('')}${st.join('')}</tbody></table></div>`;
}
// the ablation, one piece at a time
function ablationHtml(run) {
  if (!run) return `<p class="dim">The ablation is worked out from round 2's record: ${SEALING}</p>`;
  const a = CLAIMS2.ablation2(run), c = a.filter((x) => x.piece === 'corpus'), d = a.filter((x) => x.piece === 'draw'), f = a.filter((x) => x.piece === 'frozen');
  const sec = (ms) => `${(ms / 1000).toFixed(2)} s`;
  return `<div class="tablewrap"><table><caption>The corpus: the same schema, network and budget, trained on the real corpus or on a tiny pool of 40 real examples (round 1's condition), seed 101 for the pool</caption><thead><tr><th scope="col">Schema</th><th scope="col">Lift over the gate alone: real corpus</th><th scope="col">Tiny pool</th><th scope="col">New: real</th><th scope="col">Tiny</th><th scope="col">Held-out loss vs gate alone: real</th><th scope="col">Tiny</th></tr></thead><tbody>${c.map((x) => `<tr><th scope="row">${esc(NAMES[x.preset] || x.preset)}</th><td class="${okc(x.real.lift, 0.2)}">${f2(x.real.lift)}</td><td class="${okc(x.tiny.lift, 0.2)}">${f2(x.tiny.lift)}</td><td>${pct(x.real.novelty)}</td><td>${pct(x.tiny.novelty)}</td><td>×${f2(x.real.heldRatio)}</td><td>×${f2(x.tiny.heldRatio)}</td></tr>`).join('')}</tbody></table></div>
<div class="tablewrap"><table><caption>The draw: the same network, the same gate, the same unit; the lattice draw on the graphics chip or on the CPU (medians per mint of 32, mean over seeds)</caption><thead><tr><th scope="col">Schema</th><th scope="col">Left to right</th><th scope="col">Diffusion, GPU draw</th><th scope="col">Diffusion, CPU draw</th><th scope="col">Speed-up, GPU draw</th><th scope="col">Speed-up, CPU draw</th></tr></thead><tbody>${d.map((x) => `<tr><th scope="row">${esc(NAMES[x.preset] || x.preset)}</th><td>${sec(x.arMs)}</td><td>${sec(x.dMs)}</td><td>${sec(x.cMs)}</td><td class="${okc(x.gpu, 4)}">${f2(x.gpu)}×</td><td class="${okc(x.cpu, 4)}">${f2(x.cpu)}×</td></tr>`).join('')}</tbody></table></div>
<div class="tablewrap"><table><caption>Round 1's synthetic presets again, frozen (round 1's protocol, three seeds), now with the GPU draw: the secondary check</caption><thead><tr><th scope="col">Schema</th><th scope="col">Speed-up</th><th scope="col">Lift over the gate alone</th><th scope="col">New</th></tr></thead><tbody>${f.map((x) => `<tr><th scope="row">${esc(NAMES[x.preset] || x.preset)}</th><td class="${okc(x.speedup, 4)}">${f2(x.speedup)}×</td><td class="${okc(x.lift, 0.2)}">${f2(x.lift)}</td><td>${pct(x.novelty)}</td></tr>`).join('')}</tbody></table></div>`;
}
function table(run) {
  if (!run || !Array.isArray(run.presets) || !run.presets.length) return `<p class="dim">Every preset, every seed, in one table: ${SEALING}</p>`;
  const s = CLAIMS.summary(run), names = { package: 'package.json', service: 'service config', code: 'JS function', dotcube: 'dot-cube block' };
  const rows = Object.entries(s.byPreset).map(([k, b]) => {
    const ps = run.presets.filter((p) => p.id === k && !p.error), h = ps.map((p) => p.heldOut.model / p.heldOut.uniform);
    const ok = (x, bar) => (typeof x === 'number' && x >= bar ? 'pass' : 'fail');
    return `<tr><th scope="row">${esc(names[k] || k)}</th><td>${ps[0] ? ps[0].L : '—'}</td><td class="${ok(b.speedup, 4)}">${f2(b.speedup)}×</td><td>${b.dF} vs ${b.arF}</td><td class="fail">${b.netValid}/${b.netN}</td><td class="pass">${ps.reduce((a, p) => a + p.diffusion.valid, 0)}/${ps.reduce((a, p) => a + p.diffusion.n, 0)}</td><td class="${ok(b.lift, 0.2)}">${f2(b.ruleModel)} vs ${f2(b.ruleGate)}</td><td>×${f2(h.reduce((a, x) => a + x, 0) / (h.length || 1))}</td><td>${(32 * ps.length / Math.max(1e-9, ps.reduce((a, p) => a + p.diffusion.ms, 0) / 1000)).toFixed(1)}</td></tr>`;
  });
  const st = (run.strangers || []).map((x) => x.error ? `<tr><th scope="row">${esc(x.name)}</th><td colspan="8" class="fail">${esc(x.error)}</td></tr>` : `<tr><th scope="row">stranger · ${esc(x.name)}${x.inferred ? ' (no schema)' : ''}</th><td>${x.L}</td><td colspan="2">${x.train.seconds} s · ${x.train.steps} steps</td><td>—</td><td class="${x.diffusion.valid === x.diffusion.n ? 'pass' : 'fail'}">${x.diffusion.valid}/${x.diffusion.n}</td><td>novel ${x.diffusion.novel}/${x.diffusion.n}</td><td class="${x.heldOut.model / x.heldOut.uniform <= 0.75 ? 'pass' : 'fail'}">×${f2(x.heldOut.model / x.heldOut.uniform)}</td><td>${(x.diffusion.n / Math.max(1e-9, x.diffusion.ms / 1000)).toFixed(1)}</td></tr>`);
  return `<div class="tablewrap"><table><caption>Every preset over 3 sealed seeds, then the 3 stranger sets · ${esc(run.backend)} · ${run.seconds} s in all</caption><thead><tr><th scope="col">Schema</th><th scope="col">Cells</th><th scope="col">Speed-up</th><th scope="col">Network calls</th><th scope="col">Network alone valid</th><th scope="col">Gated valid</th><th scope="col">Regularities: model vs gate alone</th><th scope="col">Held-out loss vs gate alone</th><th scope="col">Structures a second (diffusion)</th></tr></thead><tbody>${rows.join('')}${st.join('')}</tbody></table></div>`;
}
// numbers inside the expanders, read from the record (never typed by hand)
function binds(run) {
  const s = CLAIMS2.summary2(run), s1 = CLAIMS.summary(S.run), set = (k, v) => { for (const e of document.querySelectorAll(`[data-bind="${k}"]`)) e.textContent = v; };
  set('minted', s.minted ? s.minted.toLocaleString() : 'every');
  set('failures', s.minted ? String(s.failures) : '0');
  set('novelty', typeof s.novelty === 'number' ? pct(s.novelty) : 'its novelty');
  set('speedup', typeof s.speedup === 'number' ? `${s.speedup.toFixed(1)}×` : 'the measured factor');
  set('speedupCpu', typeof s.speedupCpu === 'number' ? `${s.speedupCpu.toFixed(1)}×` : 'the CPU-draw factor');
  set('maxLoad', typeof s.maxLoad === 'number' ? `${s.maxLoad}%` : 'the recorded load');
  set('fallbacks', typeof s.fallbacks === 'number' ? `${s.fallbacks} of them` : 'them');
  set('speedup1', typeof s1.speedup === 'number' ? `${s1.speedup.toFixed(2)}×` : 'round 1\'s factor');
  const lifts = Object.entries(s.byPreset).map(([k, b]) => `${NAMES[k] || k} ${typeof b.lift === 'number' ? (b.lift >= 0 ? '+' : '') + b.lift.toFixed(2) : '—'}`);
  set('lifts', lifts.length ? lifts.join(', ') : 'each preset\'s lift');
}
// one real grid from the sealed run, step by step: masked cells as ▒, padding left out
function traceHtml(run, run1) {
  const p = (run && Array.isArray(run.presets) ? run.presets.find((x) => x && x.id === 'compose' && x.trace) : null) || (run1 && Array.isArray(run1.presets) ? run1.presets.find((x) => x && x.id === 'service' && x.trace) : null);
  if (!p) return `The compose preset's first sealed seed is drawn here once round 2 is on file. ${SEALING}`;
  const tok = p.trace.tokens, line = (g) => g.map((t) => (t < 0 ? '▒' : t === 0 ? '' : tok[t])).join('');
  return p.trace.steps.map((st) => `<b>step ${st.step}</b> · ${st.gate} proposal${st.gate === 1 ? '' : 's'} re-masked by the gate\n${esc(line(st.grid))}`).join('\n\n');
}
function calc() {
  const vol = +$('cVol').value, tok = +$('cTok').value, price = +$('cPrice').value;
  if (!(vol > 0) || !(tok > 0) || !(price > 0)) { $('calcOut').textContent = 'Enter your monthly volume, tokens per structure, and what you pay today for a million output tokens.'; return; }
  const tokens = vol * tok, cost = (tokens / 1e6) * price;
  $('calcOut').innerHTML = `Today: <b>${(tokens / 1e6).toLocaleString(undefined, { maximumFractionDigits: 1 })} million</b> output tokens a month, <b>${cost.toLocaleString(undefined, { maximumFractionDigits: 2 })}</b> a month at your rate, <b>${(cost * 12).toLocaleString(undefined, { maximumFractionDigits: 0 })}</b> a year. With Gate Diffusion: 0 tokens billed, and 8 network calls a structure on your own machines instead of about ${tok}.`;
}
function rejudge() {
  const again = CLAIMS.verdicts(S.run);
  $('rejudgeOut').innerHTML = S.run ? `<span class="pass">Judged again here.</span> ${again.map((v) => `${v.id} ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL' : 'pending'}`).join(', ')}` : 'There is no recorded run yet: every claim is pending.';
}

// ---- the device: WebGPU when the browser has it, else the CPU (the same maths) --------------------------------------------
async function backend() {
  if (S.be) return S.be;
  try { const g = await GPU.makeGpuBackend(); if (g) S.be = g; } catch { /* the CPU below */ }
  if (!S.be) S.be = NN.cpuBackend;
  return S.be;
}
const deviceName = () => (S.be && S.be.name === 'webgpu' ? `WebGPU (your graphics chip${S.be.draw ? ', lattice draw included' : ''})` : 'CPU (no WebGPU in this browser)');

// ---- schemas and the networks the sealed run trained --------------------------------------------------------------------
function presetSpec(id) {
  if (S.specs[id]) return S.specs[id];
  const p = PRESET.PRESETS[id]; if (!p) return null;
  const b = SCHEMA.buildSpec({ kind: p.kind, source: p.source, examples: '', oracle: p.oracle, lang: p.lang });
  return (S.specs[id] = b.error ? null : b);
}
// a real preset's gate comes from its model bundle, which carries the schema it was trained under
async function specOf(id) {
  if (S.specs[id]) return S.specs[id];
  if (PRESET.PRESETS[id]) return presetSpec(id);
  const raw = await getJSON(`data/models/${id}.json`), u = raw ? BUNDLE.unpack(raw) : null; if (!u || u.error) return null;
  const b = SCHEMA.buildSpec({ kind: u.spec.kind, source: u.spec.source, examples: '' });
  if (b.error) return null;
  S.models[id] = DENOISER.loadDenoiser(u.saved);
  return (S.specs[id] = b);
}
async function presetModel(id) {
  if (id in S.models) return S.models[id];
  const b = await getJSON(`data/models/${id}.json`), u = b ? BUNDLE.unpack(b) : null;
  return (S.models[id] = u && !u.error ? DENOISER.loadDenoiser(u.saved) : null);
}

// ---- the race ----------------------------------------------------------------------------------------------------------
const NOISE = Array.from('▚▞▙▟▛▜░▒▓◆◇◢◣◤◥#%&@$¤§');
const label = (m, t) => (t === 0 ? '·' : String(m.tokens[t]).replace(/\n/g, '⏎'));
function gridInit(el, L) {
  el.replaceChildren(...Array.from({ length: L }, () => { const c = document.createElement('span'); c.className = 'cell m'; c.textContent = NOISE[Math.floor(Math.random() * NOISE.length)]; return c; }));
}
function gridDraw(el, m, grid, events) {
  const bad = new Set((events || []).filter((e) => e.kind === 'gate').map((e) => e.cell));
  for (let i = 0; i < grid.length; i++) {
    const c = el.children[i]; if (!c) continue;
    if (grid[i] >= 0) { if (c.classList.contains('m')) { c.className = 'cell c new'; c.textContent = label(m, grid[i]); c.title = m.tokens[grid[i]] || 'end'; } else c.classList.remove('new'); }
    else c.className = bad.has(i) ? 'cell m x' : 'cell m';
  }
}
function flicker() {
  for (const id of ['dGrid', 'aGrid']) for (const c of $(id).children) if (c.classList.contains('m') && Math.random() < 0.35) c.textContent = NOISE[Math.floor(Math.random() * NOISE.length)];
}
function verdictTag(spec, text) { const j = JUDGE.judge(spec, text); return j.verdict === 'ACCEPT' ? '<span class="tag cy">gate-verified · valid</span>' : `<span class="tag rd">rejected: ${esc(j.findings.join(', '))}</span>`; }
async function race(which) {
  if (S.busy) return; S.busy = true; $('mint').disabled = true;
  try {
    const id = which || $('preset').value, mine = id === 'mine' && S.mine;
    const b = mine ? { spec: S.mine.spec, machine: S.mine.machine } : await specOf(id);
    if (!b) { $('raceOut').textContent = 'That schema did not compile.'; return; }
    const be = await backend(), net = mine ? S.mine.net : await presetModel(id), m = b.machine, play = $('slowmo').checked ? 140 : 0, seed = (Math.random() * 1e9) >>> 0;
    if (!net) { $('raceOut').textContent = 'The trained network for this schema could not be loaded; train your own below.'; return; }
    gridInit($('dGrid'), m.L); gridInit($('aGrid'), m.L); $('dOut').textContent = '';
    $('dFoot').textContent = 'running'; $('aFoot').textContent = 'waiting for its turn';
    let comp = 0, t = now();
    const d = await DIFFUSE.diffuseGrids(be, net, m, 1, { seed, steps: 8, temp: PROTOCOL.PROTOCOL.temp, onStep: async (s, commits, events) => {
      comp += now() - t; gridDraw($('dGrid'), m, commits[0], events);
      $('dHead').textContent = `step ${s} of 8 · ${s} network call${s > 1 ? 's' : ''}`;
      if (play) await sleep(play); t = now();
    } });
    comp += now() - t;
    const dText = GRAMMAR.detokenize(m, d.grids[0]), dMs = comp;
    $('dFoot').innerHTML = `<b>${dMs.toFixed(0)} ms</b> compute · ${d.stats.forwards} network calls · ${d.stats.gateRemasks} proposals re-masked by the gate`;
    $('dOut').innerHTML = `${esc(dText)}\n${verdictTag(b.spec, dText)}`;
    let comp2 = 0, calls = 0; t = now();
    $('aFoot').textContent = 'running';
    const a = await DIFFUSE.autoregressive(be, net, m, 1, { seed: seed + 1, temp: PROTOCOL.PROTOCOL.temp, onStep: async (i, commits) => {
      comp2 += now() - t; calls++; gridDraw($('aGrid'), m, commits[0], []);
      $('aHead').textContent = `cell ${i + 1} of ${m.L} · ${calls} network calls`;
      if (play) await sleep(play); t = now();
    } });
    comp2 += now() - t; gridDraw($('aGrid'), m, a.grids[0], []);
    $('aFoot').innerHTML = `<b>${comp2.toFixed(0)} ms</b> compute · ${a.stats.forwards} network calls · <b>${(comp2 / Math.max(dMs, 1e-3)).toFixed(1)}×</b> the diffusion time`;
    $('raceOut').textContent = `Device: ${deviceName()}; lattice draw on ${d.stats.draw === 'batch' ? 'the GPU' : 'the CPU'}. ${play ? 'Playback holds each network call on screen for 140 ms; the timers count compute only.' : 'Playback off: full speed.'} Network: ${mine ? 'yours' : 'trained in the sealed run (seed 101)'}.`;
  } catch (e) { $('raceOut').textContent = `Stopped: ${String(e && e.message || e)}`; }
  finally { S.busy = false; $('mint').disabled = false; }
}

// ---- your own schema: check, train, mint, export ----------------------------------------------------------------------------
const STRANGER = { invoice: 1, recipe: 1, sql: 1 }, STRANGER2 = { healthcheck: 1, build: 1, functions: 1 }, REALS = ['npm', 'pyproject', 'compose', 'js'];
// a real corpus, loaded once (its schema and its sealed split)
async function corpus(id) { if (!(id in S.corpora)) S.corpora[id] = await getJSON(`data/corpus/${id}.corpus.json`); return S.corpora[id]; }
async function fillSample() {
  const v = $('sample').value; if (!v) return;
  if (STRANGER[v] || STRANGER2[v]) { const s = await getJSON(`data/${STRANGER2[v] ? 'stranger2' : 'stranger'}/${v}.json`); if (!s) { $('checkOut').textContent = 'That set could not be loaded.'; return; } $('kind').value = s.kind; $('src').value = s.source; $('ex').value = s.examples; }
  else if (REALS.includes(v)) { const d = await corpus(v); if (!d) { $('checkOut').textContent = 'That corpus could not be loaded.'; return; } const k = REAL.REAL[v].kind; $('kind').value = k; $('src').value = JSON.stringify(d.schema, null, 1); $('ex').value = REAL.corpusExamples(PROTOCOL2.shuffleOf(d.train, (Math.random() * 1e9) >>> 0).slice(0, 600), k); }
  else { const p = PRESET.PRESETS[v]; $('kind').value = p.kind; $('src').value = p.source; $('ex').value = PRESET.joinExamples(v, PRESET.examples(v, 400, (Math.random() * 1e9) >>> 0)); }
  $('checkOut').textContent = 'Loaded. Press Check, then Train.';
}
async function loadFiles() {
  const fs = Array.from($('files').files || []), exParts = [];
  for (const f of fs) {
    const t = await f.text(), s = t.trim();
    let j = null; try { j = JSON.parse(s); } catch { j = null; }
    if (j && !Array.isArray(j) && typeof j === 'object' && (j.$schema || j.properties || j.type === 'object')) { $('kind').value = 'json'; $('src').value = s; }
    else if (j && typeof j === 'object' && Array.isArray(j.clusters)) { $('kind').value = 'dotcube'; $('src').value = s; }
    else if (j && typeof j === 'object' && Array.isArray(j.idents) && Array.isArray(j.names)) { $('kind').value = 'jsfn'; $('src').value = s; }
    else if (/^\s*function\s+\w+\s*\(/.test(s)) { $('kind').value = 'jsfn'; exParts.push(s.split(/\n\s*\n/).join('\n\n')); continue; }
    else if (/\{\{[^}]+\}\}/.test(s)) { $('kind').value = 'template'; $('src').value = s; }
    else exParts.push(s);
  }
  if (exParts.length) $('ex').value = exParts.join('\n');
  $('checkOut').textContent = `${fs.length} file${fs.length === 1 ? '' : 's'} read. Press Check.`;
}
function readInput() {
  const kind = $('kind').value, b = SCHEMA.buildSpec({ kind, source: $('src').value, examples: $('ex').value });
  return b;
}
function check() {
  const b = readInput();
  if (b.error) { $('checkOut').innerHTML = `<span class="fail">Not yet:</span> ${esc(b.error)}`; return null; }
  if ($('kind').value === 'json' && !$('src').value.trim()) $('src').value = JSON.stringify(b.schema, null, 1);
  const m = b.machine, rej = b.rejected.slice(0, 3).map((r) => `#${r.n} ${r.why}`).join('; ');
  $('checkOut').innerHTML = `<span class="pass">The gate is built:</span> ${m.L} cells, ${m.S} automaton states, ${m.E} transitions, ${m.V} tokens. ${b.grids.length} examples read${b.rejected.length ? `, ${b.rejected.length} refused (${esc(rej)})` : ''}.${b.grids.length < 20 ? ' <span class="fail">Give at least 20 examples to train on.</span>' : ''}`;
  return b.grids.length >= 20 ? b : null;
}
function drawCurve(curve) {
  const c = $('curve'), g = c.getContext && c.getContext('2d'); if (!g || !curve.length) return;
  g.clearRect(0, 0, c.width, c.height);
  const mx = Math.max(...curve), mn = Math.min(...curve), sm = [];
  for (let i = 0; i < curve.length; i++) { const w = curve.slice(Math.max(0, i - 9), i + 1); sm.push(w.reduce((a, x) => a + x, 0) / w.length); }
  g.strokeStyle = '#49e8c8'; g.lineWidth = 2; g.beginPath();
  sm.forEach((y, i) => { const X = (i / Math.max(1, sm.length - 1)) * (c.width - 4) + 2, Y = c.height - 4 - ((y - mn) / Math.max(1e-9, mx - mn)) * (c.height - 8); i ? g.lineTo(X, Y) : g.moveTo(X, Y); });
  g.stroke();
}
async function trainMine() {
  if (S.busy) return;
  const b = check(); if (!b) return;
  S.busy = true; S.stop = false; $('train').disabled = true; $('stop').disabled = false;
  try {
    const be = await backend(), m = b.machine, n = b.grids.length, hold = Math.max(1, Math.min(100, Math.floor(n * 0.1)));
    const trainGrids = b.grids.slice(0, n - hold), held = b.grids.slice(n - hold), secs = Math.max(5, Math.min(600, +$('secs').value || 60));
    const net = DENOISER.makeDenoiser({ V: m.V, L: m.L, seed: (Math.random() * 1e9) >>> 0 }), curve = [];
    const t0 = now();
    const tr = await DIFFUSE.train(be, net, m, trainGrids, { seconds: secs, steps: 100000, batch: 32, lr: 3e-3, seed: 9, stop: () => S.stop, onStep: async (s, loss) => {
      curve.push(loss);
      if (s % 3 === 0 || s < 4) { drawCurve(curve); $('trainOut').textContent = `step ${s} · loss ${loss.toFixed(3)} · ${((now() - t0) / 1000).toFixed(1)} of ${secs} s · ${deviceName()}`; }
      if (be.name !== 'webgpu' && s % 2 === 0) await sleep(0);
    } });
    const h = await DIFFUSE.heldOut(be, net, m, held, { seed: 5 });
    drawCurve(curve);
    const spec = { ...b.spec, source: b.spec.kind === 'json' ? JSON.stringify(b.schema) : b.spec.kind === 'dotcube' || b.spec.kind === 'jsfn' ? JSON.stringify(b.spec.vocab) : b.spec.template };
    S.mine = { spec: b.spec, bundleSpec: { kind: spec.kind, source: spec.source, lang: spec.lang || null, oracle: spec.oracle || null }, machine: m, net, texts: new Set(b.texts.slice(0, n - hold)), meta: { steps: tr.steps, seconds: +tr.seconds.toFixed(1), heldOut: h, examples: n, device: be.name, made: new Date().toISOString() } };
    $('trainOut').innerHTML = `<span class="pass">Trained:</span> ${tr.steps} steps in ${tr.seconds.toFixed(1)} s on ${esc(deviceName())}. On ${hold} examples it never saw, it pays ${h.model.toFixed(3)} nats a choice against ${h.uniform.toFixed(3)} for the gate alone (×${(h.model / Math.max(h.uniform, 1e-9)).toFixed(2)}).`;
    for (const id of ['mintMine', 'race2', 'dlBundle', 'dlMinter']) $(id).disabled = false;
    addMineOption();
  } catch (e) { $('trainOut').textContent = `Stopped: ${String(e && e.message || e)}`; }
  finally { S.busy = false; $('train').disabled = false; $('stop').disabled = true; }
}
function addMineOption() { if (!$('preset').querySelector('option[value="mine"]')) { const o = document.createElement('option'); o.value = 'mine'; o.textContent = 'Your model'; $('preset').appendChild(o); } }
async function mintMine() {
  if (!S.mine || S.busy) return; S.busy = true;
  try {
    const be = await backend(), N = Math.max(1, Math.min(256, +$('howmany').value || 16)), t = now();
    const d = await DIFFUSE.diffuseGrids(be, S.mine.net, S.mine.machine, N, { seed: (Math.random() * 1e9) >>> 0, temp: PROTOCOL.PROTOCOL.temp }), ms = now() - t;
    S.minted = d.grids.map((g) => GRAMMAR.detokenize(S.mine.machine, g));
    const ok = S.minted.filter((x) => JUDGE.judge(S.mine.spec, x).verdict === 'ACCEPT').length, novel = S.minted.filter((x) => !S.mine.texts.has(x)).length;
    $('mineOut').innerHTML = `<p class="out"><span class="pass">${ok} of ${N} pass the independent judge</span> · ${novel} new (not in your examples) · ${ms.toFixed(0)} ms for all ${N} at once, 8 network calls.</p>` + S.minted.map((x) => `<pre class="minted">${esc(x)}\n${verdictTag(S.mine.spec, x)}${S.mine.texts.has(x) ? ' <span class="tag off">copy of an example</span>' : ' <span class="tag cy">new</span>'}</pre>`).join('');
    $('dlMinted').disabled = false;
  } catch (e) { $('mineOut').textContent = `Stopped: ${String(e && e.message || e)}`; }
  finally { S.busy = false; }
}
function save(name, text, type) { const u = URL.createObjectURL(new Blob([text], { type })); const a = document.createElement('a'); a.href = u; a.download = name; document.body.appendChild(a); a.click(); a.remove(); setTimeout(() => URL.revokeObjectURL(u), 4000); }
function bundleText() { return JSON.stringify(BUNDLE.pack(S.mine.bundleSpec, DENOISER.saveDenoiser(S.mine.net), S.mine.meta)); }
function dlMinted() { if (!S.minted.length) return; save('minted.jsonl', S.minted.map((x) => (S.mine.spec.kind === 'json' ? x : JSON.stringify(x))).join('\n') + '\n', 'application/x-ndjson'); $('exportOut').textContent = `${S.minted.length} structures saved as minted.jsonl.`; }
function dlBundle() { if (!S.mine) return; const t = bundleText(); save('gate-diffusion-bundle.json', t, 'application/json'); $('exportOut').textContent = `Bundle saved: your schema and your network (${(t.length / 1e6).toFixed(2)} MB). Load it here, or in the offline minter, to mint again.`; }
async function dlMinter() {
  if (!S.mine) return;
  let html = '';
  try { const r = await fetch(location.href.split('#')[0], { cache: 'force-cache' }); if (r.ok) html = await r.text(); } catch { html = ''; }
  if (!html.includes('</body>')) html = '<!doctype html>\n' + document.documentElement.outerHTML;
  html = html.replace(/<script type="application\/json" id="preload">[\s\S]*?<\/script>\n?/, '');
  const at = html.lastIndexOf('</body>'), block = `<script type="application/json" id="preload">${bundleText().replace(/</g, '\\u003c')}<\/script>\n`;
  save('gate-diffusion-minter.html', html.slice(0, at) + block + html.slice(at), 'text/html');
  $('exportOut').textContent = 'Offline minter saved: this page with your model inside. Open it anywhere, with no network, and press Mint from your model.';
}
function useBundle(obj, where) {
  const u = BUNDLE.unpack(obj); if (u.error) { $('exportOut').textContent = `Not loaded: ${u.error}.`; return false; }
  const b = SCHEMA.buildSpec({ kind: u.spec.kind, source: u.spec.source, examples: '', lang: u.spec.lang, oracle: u.spec.oracle });
  if (b.error) { $('exportOut').textContent = `Not loaded: ${b.error}.`; return false; }
  const net = DENOISER.loadDenoiser(u.saved);
  if (!net || net.cfg.L !== b.machine.L || net.cfg.V !== b.machine.V) { $('exportOut').textContent = 'Not loaded: the network does not fit the gate its schema builds.'; return false; }
  S.mine = { spec: b.spec, bundleSpec: u.spec, machine: b.machine, net, texts: new Set(), meta: u.meta };
  for (const id of ['mintMine', 'race2', 'dlBundle', 'dlMinter']) $(id).disabled = false;
  addMineOption(); $('kind').value = u.spec.kind; $('src').value = u.spec.source;
  $('exportOut').innerHTML = `<span class="pass">Loaded${where ? ' ' + esc(where) : ''}:</span> a ${esc(u.spec.kind)} generator, ${b.machine.L} cells, trained ${esc(u.meta.steps ?? '?')} steps. Press Mint from your model.`;
  return true;
}
async function loadBundle() { const f = ($('bundleIn').files || [])[0]; if (!f) return; try { useBundle(JSON.parse(await f.text()), 'from your file'); } catch { $('exportOut').textContent = 'Not loaded: that file is not JSON.'; } }

// ---- run the sealed protocol again, here -----------------------------------------------------------------------------------
async function rerun() {
  if (S.busy) return; S.busy = true; $('rerun').disabled = true;
  try {
    const be = await backend(), strangers = [];
    for (const n of ['invoice', 'recipe', 'sql']) { const s = await getJSON(`data/stranger/${n}.json`); if (s) strangers.push(s); }
    const sealMode = /[?&]seal=1/.test(location.search);
    const run = await PROTOCOL.runAll(be, { strangers, keepModels: sealMode, onProgress: (t) => { $('rejudgeOut').textContent = `Running on ${deviceName()}: ${t}…`; } });
    if (sealMode) {
      for (const p of run.presets) if (p.model) { await fetch(`/model/${p.id}`, { method: 'POST', body: JSON.stringify(BUNDLE.pack({ kind: PRESET.PRESETS[p.id].kind, source: PRESET.PRESETS[p.id].source, lang: PRESET.PRESETS[p.id].lang || null, oracle: PRESET.PRESETS[p.id].oracle || null }, p.model, { seed: p.seed, steps: p.train.steps, seconds: p.train.seconds }, { half: true })) }); delete p.model; }
      await fetch('/record', { method: 'POST', body: JSON.stringify(run) });
    }
    const v = CLAIMS.verdicts(run);
    $('rejudgeOut').innerHTML = `<span class="pass">Run again here in ${run.seconds} s.</span> ${v.map((x) => `${x.id} ${x.pass ? 'pass' : 'FAIL'} (${esc(x.result)})`).join(' · ')}`;
  } catch (e) { $('rejudgeOut').textContent = `Stopped: ${String(e && e.message || e)}`; }
  finally { S.busy = false; $('rerun').disabled = false; }
}

// one unit of the sealed run, in a fresh page (scripts/headless.mjs units drives them in the protocol's order): the sealed
// runPreset / runStranger, the device's pool emptied first, an error recorded against the unit, the result posted
async function sealUnit(key) {
  const be = await backend(), [kind, a, b] = key.split('_'), STR = ['invoice', 'recipe', 'sql'];
  if (be && typeof be.trim === 'function') be.trim();
  let r;
  try {
    if (kind === 'preset') r = await PROTOCOL.runPreset(be, a, Number(b), { keepModels: true });
    else { const s = await getJSON(`data/stranger/${a}.json`); r = await PROTOCOL.runStranger(be, s, PROTOCOL.PROTOCOL.seeds[STR.indexOf(a) % PROTOCOL.PROTOCOL.seeds.length], {}); }
  } catch (e) { r = kind === 'preset' ? { id: a, seed: Number(b), error: String(e && e.message || e) } : { name: a, error: String(e && e.message || e) }; }
  if (r.model) { const p = PRESET.PRESETS[r.id]; await fetch(`/model/${r.id}`, { method: 'POST', body: JSON.stringify(BUNDLE.pack({ kind: p.kind, source: p.source, lang: p.lang || null, oracle: p.oracle || null }, r.model, { seed: r.seed, steps: r.train.steps, seconds: r.train.seconds }, { half: true })) }); delete r.model; }
  await fetch(`/unit/${key}`, { method: 'POST', body: JSON.stringify({ ...r, backend: be && be.name }) });
  return r.error ? `error: ${r.error}` : 'ok';
}

// one unit of ROUND 2's sealed run (scripts/headless.mjs units2): a real preset on a seed, the tiny-pool ablation of a real
// preset, a round-2 stranger set, or round 1's frozen synthetic preset on a seed; posted to /unit2/<key>
async function sealUnit2(key) {
  const be = await backend(), [kind, a, b] = key.split('_'), P2 = PROTOCOL2.PROTOCOL2;
  if (be && typeof be.trim === 'function') be.trim();
  let r;
  try {
    if (kind === 'real') r = await PROTOCOL2.runReal(be, a, Number(b), await corpus(a), { keepModels: true });
    else if (kind === 'tiny') r = await PROTOCOL2.runTiny(be, a, await corpus(a), {});
    else if (kind === 'frozen') r = await PROTOCOL.runPreset(be, a, Number(b), {});
    else { const s = await getJSON(`data/stranger2/${a}.json`); r = await PROTOCOL.runStranger(be, s, P2.seeds[P2.strangers.indexOf(a) % P2.seeds.length], {}); }
  } catch (e) { r = kind === 'stranger2' ? { name: a, error: String(e && e.message || e) } : { id: a, seed: Number(b) || P2.tinySeed, error: String(e && e.message || e) }; }
  if (r.model) { const d = await corpus(r.id); await fetch(`/model/${r.id}`, { method: 'POST', body: JSON.stringify(BUNDLE.pack({ kind: REAL.REAL[r.id].kind, source: JSON.stringify(d.schema), lang: null, oracle: null }, r.model, { seed: r.seed, steps: r.train.steps, seconds: r.train.seconds }, { half: true })) }); delete r.model; }
  await fetch(`/unit2/${key}`, { method: 'POST', body: JSON.stringify({ ...r, backend: be && be.name, drawCheck: be && be.drawCheck }) });
  return r.error ? `error: ${r.error}` : 'ok';
}

// ---- start --------------------------------------------------------------------------------------------------------------
const ready = (async () => {
  const published = await getJSON('data/published.json');
  S.run = published && published.run ? await getJSON('data/run.json') : null;   // asked for only when it is on file
  S.run2 = published && published.run2 ? await getJSON('data/run2.json') : null;
  render();
  $('rejudge').addEventListener('click', rejudge);
  $('rerun').addEventListener('click', rerun);
  $('calc').addEventListener('click', calc);
  $('mint').addEventListener('click', () => race());
  $('race2').addEventListener('click', () => { $('preset').value = 'mine'; location.hash = 'top'; race('mine'); });
  $('check').addEventListener('click', check);
  $('train').addEventListener('click', trainMine);
  $('stop').addEventListener('click', () => { S.stop = true; });
  $('mintMine').addEventListener('click', mintMine);
  $('dlMinted').addEventListener('click', dlMinted);
  $('dlBundle').addEventListener('click', dlBundle);
  $('dlMinter').addEventListener('click', dlMinter);
  $('sample').addEventListener('change', fillSample);
  $('files').addEventListener('change', loadFiles);
  $('bundleIn').addEventListener('change', loadBundle);
  if (!LIVE) return;
  document.documentElement.classList.add('js');
  S.crystal = CRYSTAL.mount($('crystal'), { energy: 0.9 });
  if (S.crystal) { render(); S.crystal.onHover((i) => { const v = S.verdicts[i]; if (v) $('facet').innerHTML = `<b>${v.id} ${esc(v.name)}</b> · ${v.pass === true ? 'pass' : v.pass === false ? 'FAIL, kept' : 'sealing now'} · ${esc(v.result)}`; }); HOUSE.bindScroll(S.crystal, 0.9); }
  HOUSE.reveal(document); HOUSE.light(document);
  setInterval(flicker, 90);
  const pre = $('preload');
  if (pre) { try { if (useBundle(JSON.parse(pre.textContent), 'inside this offline minter')) { $('preset').value = 'mine'; } } catch { /* the presets still race */ } }
  const sp = await specOf($('preset').value); if (sp) { gridInit($('dGrid'), sp.machine.L); gridInit($('aGrid'), sp.machine.L); }
  $('preset').addEventListener('change', async () => { const id = $('preset').value, b = id === 'mine' ? S.mine : await specOf(id); if (b) { gridInit($('dGrid'), b.machine.L); gridInit($('aGrid'), b.machine.L); } $('dOut').textContent = ''; });
  await backend(); $('raceOut').textContent = `Device: ${deviceName()}. Press Mint from noise.`;
  if ('serviceWorker' in navigator && location.protocol === 'https:') navigator.serviceWorker.register('sw.js').catch(() => {});
})();
window.__build = { ready, S, render, rejudge, race, rerun, sealUnit, sealUnit2, K: { GRAMMAR, SCHEMA, JUDGE, DENOISER, DIFFUSE, PRESET, BUNDLE, PROTOCOL, CLAIMS, NN, GPU, JSFN, DRAW, REAL, PROTOCOL2, CLAIMS2 } };
