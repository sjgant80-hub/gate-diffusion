// protocol.mjs — the sealed run, as code. The page runs THIS file to make the record and a visitor can run it again in
// their own tab: the same presets, the same seeds, the same budgets, the same judge. Nothing here is tuned after the seal.
//   PROTOCOL                         the fixed plan (presets, seeds, sizes, budgets, the three stranger sets)
//   runPreset(be, id, seed, opt)     train on a preset's examples, then mint with diffusion, left-to-right, the gate alone
//                                    and the network alone; every minted structure judged independently
//   runStranger(be, set, seed, opt)  a stranger's schema (or no schema) and examples, a 60-second training budget, then mint
//   runAll(be, opt)                  the whole protocol → the record src/claims.mjs rules on
import { PRESETS, examples, joinExamples, ruleRate } from './presets.mjs';
import { buildSpec } from './schema.mjs';
import { detokenize } from './grammar.mjs';
import { judge } from './judge.mjs';
import { makeDenoiser, saveDenoiser } from './denoiser.mjs';
import { train, diffuseGrids, autoregressive, heldOut } from './diffuse.mjs';

export const PROTOCOL = Object.freeze({
  v: 'gate-diffusion-protocol/1',
  presets: ['package', 'service', 'code', 'dotcube'],
  seeds: [101, 202, 303],
  trainExamples: 500, heldOutExamples: 100, mint: 32, steps: 8,
  trainSeconds: null, trainStepsMax: 400, batch: 32, lr: 3e-3, timingReps: 3, temp: 0.5,
  strangerSeconds: 60, strangerHeldOut: 100,
});

const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
const judged = (spec, texts) => texts.filter((t) => judge(spec, t).verdict === 'ACCEPT').length;

// the two timed modes run timingReps times each, interleaved (diffusion, left to right, diffusion, …), and each keeps the
// MEDIAN wall-clock: one burst of load on the machine cannot decide a speed claim either way. Every repetition's structures
// are judged and counted.
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
async function mintAll(be, net, b, opt, seed) {
  const m = b.machine, N = opt.mint, texts = (r) => r.grids.map((g) => detokenize(m, g)), reps = Math.max(1, opt.timingReps || 1);
  const dv = [], av = [], dMs = [], aMs = []; let d = null, a = null;
  for (let k = 0; k < reps; k++) {
    let t = now(); const dk = await diffuseGrids(be, net, m, N, { seed: seed + 1 + 10 * k, steps: opt.steps, temp: opt.temp }); dMs.push(now() - t);
    t = now(); const ak = await autoregressive(be, net, m, N, { seed: seed + 2 + 10 * k, temp: opt.temp }); aMs.push(now() - t);
    dv.push(...texts(dk)); av.push(...texts(ak)); if (!d) { d = dk; a = ak; }
  }
  const g = await diffuseGrids(be, null, m, N, { seed: seed + 3, steps: opt.steps });
  const u = await diffuseGrids(be, net, m, N, { seed: seed + 4, steps: opt.steps, gate: false, temp: opt.temp });
  return { dv, av, gv: texts(g), uv: texts(u), d, a, dMs: median(dMs), aMs: median(aMs), dAll: dMs, aAll: aMs };
}

/** runPreset(be, id, seed, opt) → the record of one preset on one seed */
export async function runPreset(be, id, seed, opt = {}) {
  const P = { ...PROTOCOL, ...opt }, p = PRESETS[id];
  const ex = examples(id, P.trainExamples + P.heldOutExamples, seed);
  const b = buildSpec({ kind: p.kind, source: p.source, examples: joinExamples(id, ex), oracle: p.oracle, lang: p.lang });
  if (b.error) return { id, seed, error: b.error };
  const m = b.machine, trainGrids = b.grids.slice(0, P.trainExamples), held = b.grids.slice(P.trainExamples);
  if (!trainGrids.length) return { id, seed, error: 'no examples to train on' };
  const net = makeDenoiser({ V: m.V, L: m.L, seed });
  const tr = await train(be, net, m, trainGrids, { steps: P.trainStepsMax, seconds: P.trainSeconds, batch: P.batch, lr: P.lr, seed: seed + 9, onStep: opt.onTrain });
  const h = await heldOut(be, net, m, held, { seed: seed + 5 });
  const r = await mintAll(be, net, b, P, seed);
  const seen = new Set(b.texts.slice(0, P.trainExamples));
  return {
    id, seed, L: m.L, S: m.S, E: m.E, V: m.V, examples: b.grids.length, rejected: b.rejected.length,
    train: { steps: tr.steps, seconds: +tr.seconds.toFixed(2), first: +(tr.curve[0] || 0).toFixed(4), last: +avgTail(tr.curve).toFixed(4) },
    heldOut: { model: +h.model.toFixed(4), uniform: +h.uniform.toFixed(4), cells: h.cells },
    diffusion: { ms: Math.round(r.dMs), runs: r.dAll.map(Math.round), forwards: r.d.stats.forwards, n: r.dv.length, valid: judged(b.spec, r.dv), novel: r.dv.filter((x) => !seen.has(x)).length, rule: ruleRate(id, r.dv), gateRemasks: r.d.stats.gateRemasks, forced: r.d.stats.forced },
    autoregressive: { ms: Math.round(r.aMs), runs: r.aAll.map(Math.round), forwards: r.a.stats.forwards, n: r.av.length, valid: judged(b.spec, r.av), rule: ruleRate(id, r.av) },
    gateOnly: { n: r.gv.length, valid: judged(b.spec, r.gv), rule: ruleRate(id, r.gv) },
    networkOnly: { n: r.uv.length, valid: judged(b.spec, r.uv) },
    dataRule: ruleRate(id, b.texts.slice(0, P.trainExamples)),
    samples: r.dv.slice(0, 3),
    // the first seed keeps a step-by-step trace of one minted grid (the page draws HOW IT WORKS from it) and, when asked,
    // its trained network (the page races these)
    trace: seed === P.seeds[0] ? { tokens: m.tokens, steps: r.d.trace.map((t) => ({ step: t.step, grid: Array.from(t.grid), gate: t.events.filter((e) => e.kind === 'gate').length })) } : undefined,
    model: seed === P.seeds[0] && opt.keepModels ? saveDenoiser(net) : undefined,
  };
}
const avgTail = (c) => { const t = c.slice(-20); return t.length ? t.reduce((a, x) => a + x, 0) / t.length : 0; };

/** runStranger(be, set, seed, opt) — set = { name, kind, source, examples, lang } as a stranger would bring it */
export async function runStranger(be, set, seed, opt = {}) {
  const P = { ...PROTOCOL, ...opt }, t0 = now();
  const b = buildSpec({ kind: set.kind, source: set.source, examples: set.examples, lang: set.lang });
  if (b.error) return { name: set.name, error: b.error };
  const m = b.machine, n = b.grids.length, held = b.grids.slice(n - P.strangerHeldOut), trainGrids = b.grids.slice(0, n - P.strangerHeldOut);
  if (!trainGrids.length) return { name: set.name, error: 'no examples to train on' };
  const net = makeDenoiser({ V: m.V, L: m.L, seed });
  const tr = await train(be, net, m, trainGrids, { steps: P.trainStepsMax, seconds: P.strangerSeconds, batch: P.batch, lr: P.lr, seed: seed + 9, onStep: opt.onTrain });
  const h = await heldOut(be, net, m, held, { seed: seed + 5 });
  let t = now(); const d = await diffuseGrids(be, net, m, P.mint, { seed: seed + 1, steps: P.steps, temp: P.temp }); const dMs = now() - t;
  const dv = d.grids.map((g) => detokenize(m, g)), seen = new Set(b.texts.slice(0, trainGrids.length));
  return {
    name: set.name, kind: set.kind, inferred: set.kind === 'json' && !String(set.source || '').trim(), L: m.L, S: m.S, V: m.V, examples: n, rejected: b.rejected.length,
    train: { steps: tr.steps, seconds: +tr.seconds.toFixed(2), first: +(tr.curve[0] || 0).toFixed(4), last: +avgTail(tr.curve).toFixed(4) },
    heldOut: { model: +h.model.toFixed(4), uniform: +h.uniform.toFixed(4), cells: h.cells },
    diffusion: { ms: Math.round(dMs), n: dv.length, valid: judged(b.spec, dv), novel: dv.filter((x) => !seen.has(x)).length },
    wallSeconds: +((now() - t0) / 1000).toFixed(2), samples: dv.slice(0, 3),
  };
}

// one unit of the run: the device's buffer pool is emptied first (a long run meets many shapes), and an error is RECORDED
// against that unit (D1 then fails) instead of losing every unit already run
async function unit(be, fn, label) {
  if (be && typeof be.trim === 'function') be.trim();
  try { return await fn(); } catch (e) { return { ...label, error: String(e && e.message || e) }; }
}
/** runAll(be, opt) → the whole record. opt.strangers = the three stranger sets; opt.onProgress(text) for the page */
export async function runAll(be, opt = {}) {
  const P = { ...PROTOCOL, ...opt }, say = opt.onProgress || (() => {}), presets = [], strangers = [], t0 = now();
  for (const id of P.presets) for (const seed of P.seeds) { say(`${id} · seed ${seed}`); presets.push(await unit(be, () => runPreset(be, id, seed, opt), { id, seed })); }
  for (const [i, set] of (opt.strangers || []).entries()) { say(`stranger ${set.name}`); strangers.push(await unit(be, () => runStranger(be, set, P.seeds[i % P.seeds.length], opt), { name: set.name })); }
  return { v: 'gate-diffusion-run/1', protocol: PROTOCOL, backend: be && be.name, presets, strangers, seconds: +((now() - t0) / 1000).toFixed(1) };
}
