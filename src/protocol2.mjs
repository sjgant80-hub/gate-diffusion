// protocol2.mjs — ROUND 2's sealed run, as code. The substrate change is the INPUT: four real corpora (src/real.mjs,
// data/corpus/) in place of round 1's seeded generators, and the lattice draw moved onto the graphics chip
// (src/draw.mjs, page/gpu.mjs). The network, its size, its training budget and the sampler's schedule are round 1's.
//   PROTOCOL2                        the fixed plan
//   runReal(be, id, seed, doc, opt)  train on a real corpus's training split, judge on its sealed held-out split, then mint
//                                    with diffusion (lattice draw on the GPU), diffusion (lattice draw on the CPU), left to
//                                    right, the gate alone and the network alone; the three timed modes interleaved, medians
//   runTiny(be, id, doc, opt)        the ablation: the same schema, the same budget, trained on a TINY pool of 40 real
//                                    examples (round 1's condition: few distinct values), judged the same way
//   shuffleOf(list, seed)            the seeded order a seed trains in
// Every minted structure is judged by src/judge.mjs (which shares no code with the gate). Nothing here is tuned after the seal.
import { mulberry32 } from '../vendor/stitch/kernel.mjs';
import { REAL as SETS, realRuleRate, corpusExamples } from './real.mjs';
import { PROTOCOL as ROUND1 } from './protocol.mjs';
import { buildSpec } from './schema.mjs';
import { detokenize } from './grammar.mjs';
import { judge } from './judge.mjs';
import { makeDenoiser, saveDenoiser } from './denoiser.mjs';
import { train, diffuseGrids, autoregressive, heldOut } from './diffuse.mjs';

export const PROTOCOL2 = Object.freeze({
  v: 'gate-diffusion-protocol/2',
  presets: ['npm', 'pyproject', 'compose', 'js'],
  seeds: [101, 202, 303],
  trainMax: 2000, heldOutMax: 200, tinyPool: 40, tinySeed: 101,
  mint: 32, steps: 8, trainStepsMax: 400, batch: 32, lr: 3e-3, timingReps: 3, temp: 0.5,
  strangers: ['healthcheck', 'build', 'functions'], strangerSeconds: 60, strangerHeldOut: 100,
  frozen: Object.freeze({ presets: ROUND1.presets, seeds: ROUND1.seeds }),
  quietLoad: 35,
});

const now = () => (typeof performance !== 'undefined' && performance.now ? performance.now() : Date.now());
const judged = (spec, texts) => texts.filter((t) => judge(spec, t).verdict === 'ACCEPT').length;
const median = (xs) => { const s = [...xs].sort((a, b) => a - b); return s[Math.floor(s.length / 2)]; };
const avgTail = (c) => { const t = c.slice(-20); return t.length ? t.reduce((a, x) => a + x, 0) / t.length : 0; };
/** shuffleOf(list, seed) → a copy of the list in the seed's order (Fisher–Yates) */
export function shuffleOf(list, seed) {
  const a = Array.isArray(list) ? [...list] : [], rng = mulberry32((seed >>> 0) || 1);
  for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rng() * (i + 1)); [a[i], a[j]] = [a[j], a[i]]; }
  return a;
}
// the corpus read into the gate: training texts first, then the held-out texts; every one must fit the schema
function prepare(id, doc, trainTexts, P) {
  const p = SETS[id];
  if (!p) return { error: `no preset ${id}` };
  if (!doc || !Array.isArray(doc.train) || !Array.isArray(doc.heldOut) || !doc.schema) return { error: 'no corpus' };
  const held = doc.heldOut.slice(0, P.heldOutMax);
  const b = buildSpec({ kind: p.kind, source: JSON.stringify(doc.schema), examples: corpusExamples([...trainTexts, ...held], p.kind) });
  if (b.error) return { error: b.error };
  if (b.rejected.length || b.grids.length !== trainTexts.length + held.length) return { error: `${b.rejected.length} corpus records do not fit the schema` };
  return { b, trainGrids: b.grids.slice(0, trainTexts.length), heldGrids: b.grids.slice(trainTexts.length), held };
}

/** runReal(be, id, seed, doc, opt) → the record of one real preset on one seed */
export async function runReal(be, id, seed, doc, opt = {}) {
  const P = { ...PROTOCOL2, ...opt }, trainTexts = shuffleOf(doc && doc.train, seed).slice(0, P.trainMax);
  if (!trainTexts.length) return { id, seed, error: 'no examples to train on' };
  const q = prepare(id, doc, trainTexts, P); if (q.error) return { id, seed, error: q.error };
  const { b, trainGrids, heldGrids } = q, m = b.machine, net = makeDenoiser({ V: m.V, L: m.L, seed });
  const tr = await train(be, net, m, trainGrids, { steps: P.trainStepsMax, batch: P.batch, lr: P.lr, seed: seed + 9, onStep: opt.onTrain });
  const h = await heldOut(be, net, m, heldGrids, { seed: seed + 5 });
  const texts = (r) => r.grids.map((g) => detokenize(m, g)), N = P.mint, reps = Math.max(1, P.timingReps);
  const gpu = !!(be && typeof be.draw === 'function');
  // the three timed modes, interleaved, each repeated; each keeps its median wall-clock and every repetition is judged
  const T = { d: [], c: [], a: [] }, V = { d: [], c: [], a: [] }; let first = null, firstA = null, firstC = null;
  for (let k = 0; k < reps; k++) {
    let t = now(); const dk = await diffuseGrids(be, net, m, N, { seed: seed + 1 + 10 * k, steps: P.steps, temp: P.temp }); T.d.push(now() - t);
    t = now(); const ck = await diffuseGrids(be, net, m, N, { seed: seed + 6 + 10 * k, steps: P.steps, temp: P.temp, gpuDraw: false }); T.c.push(now() - t);
    t = now(); const ak = await autoregressive(be, net, m, N, { seed: seed + 2 + 10 * k, temp: P.temp }); T.a.push(now() - t);
    V.d.push(...texts(dk)); V.c.push(...texts(ck)); V.a.push(...texts(ak));
    if (!first) { first = dk; firstC = ck; firstA = ak; }
  }
  const g = await diffuseGrids(be, null, m, N, { seed: seed + 3, steps: P.steps });
  const u = await diffuseGrids(be, net, m, N, { seed: seed + 4, steps: P.steps, gate: false, temp: P.temp });
  const gv = texts(g), uv = texts(u), seen = new Set(trainTexts);
  const ms = (xs) => Math.round(median(xs));
  return {
    id, seed, L: m.L, S: m.S, E: m.E, V: m.V, trained: trainTexts.length, heldOutN: heldGrids.length, gpuDraw: gpu,
    train: { steps: tr.steps, seconds: +tr.seconds.toFixed(2), first: +(tr.curve[0] || 0).toFixed(4), last: +avgTail(tr.curve).toFixed(4) },
    heldOut: { model: +h.model.toFixed(4), uniform: +h.uniform.toFixed(4), cells: h.cells },
    diffusion: { ms: ms(T.d), runs: T.d.map(Math.round), forwards: first.stats.forwards, draw: first.stats.draw, drawFallbacks: first.stats.drawFallbacks, n: V.d.length, valid: judged(b.spec, V.d), novel: V.d.filter((x) => !seen.has(x)).length, rule: realRuleRate(id, V.d), gateRemasks: first.stats.gateRemasks, forced: first.stats.forced },
    diffusionCpu: { ms: ms(T.c), runs: T.c.map(Math.round), forwards: firstC.stats.forwards, draw: firstC.stats.draw, n: V.c.length, valid: judged(b.spec, V.c), novel: V.c.filter((x) => !seen.has(x)).length, rule: realRuleRate(id, V.c) },
    autoregressive: { ms: ms(T.a), runs: T.a.map(Math.round), forwards: firstA.stats.forwards, n: V.a.length, valid: judged(b.spec, V.a), rule: realRuleRate(id, V.a) },
    gateOnly: { n: gv.length, valid: judged(b.spec, gv), rule: realRuleRate(id, gv) },
    networkOnly: { n: uv.length, valid: judged(b.spec, uv) },
    dataRule: realRuleRate(id, trainTexts), heldOutRule: realRuleRate(id, q.held),
    samples: V.d.slice(0, 3),
    trace: seed === P.seeds[0] ? { tokens: m.tokens, steps: first.trace.map((t) => ({ step: t.step, grid: Array.from(t.grid), gate: t.events.filter((e) => e.kind === 'gate').length })) } : undefined,
    model: seed === P.seeds[0] && opt.keepModels ? saveDenoiser(net) : undefined,
  };
}

/** runTiny(be, id, doc, opt) → the tiny-pool ablation: 40 real training examples, the same budget, the same judging */
export async function runTiny(be, id, doc, opt = {}) {
  const P = { ...PROTOCOL2, ...opt }, seed = P.tinySeed, trainTexts = shuffleOf(doc && doc.train, seed).slice(0, P.tinyPool);
  if (!trainTexts.length) return { id, seed, tiny: true, error: 'no examples to train on' };
  const q = prepare(id, doc, trainTexts, P); if (q.error) return { id, seed, tiny: true, error: q.error };
  const { b, trainGrids, heldGrids } = q, m = b.machine, net = makeDenoiser({ V: m.V, L: m.L, seed });
  const tr = await train(be, net, m, trainGrids, { steps: P.trainStepsMax, batch: P.batch, lr: P.lr, seed: seed + 9 });
  const h = await heldOut(be, net, m, heldGrids, { seed: seed + 5 });
  const d = await diffuseGrids(be, net, m, P.mint, { seed: seed + 1, steps: P.steps, temp: P.temp }), g = await diffuseGrids(be, null, m, P.mint, { seed: seed + 3, steps: P.steps });
  const dv = d.grids.map((x) => detokenize(m, x)), gv = g.grids.map((x) => detokenize(m, x)), seen = new Set(trainTexts);
  return {
    id, seed, tiny: true, trained: trainTexts.length, heldOutN: heldGrids.length,
    train: { steps: tr.steps, seconds: +tr.seconds.toFixed(2), last: +avgTail(tr.curve).toFixed(4) },
    heldOut: { model: +h.model.toFixed(4), uniform: +h.uniform.toFixed(4), cells: h.cells },
    diffusion: { n: dv.length, valid: judged(b.spec, dv), novel: dv.filter((x) => !seen.has(x)).length, rule: realRuleRate(id, dv) },
    gateOnly: { n: gv.length, valid: judged(b.spec, gv), rule: realRuleRate(id, gv) },
    samples: dv.slice(0, 3),
  };
}
