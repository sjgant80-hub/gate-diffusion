import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as D from '../src/diffuse.mjs';
import { compileGrammar, accepts, detokenize, tokenize, allowed, obj, oneOf, chars, seq, lit, rep } from '../src/grammar.mjs';
import { makeDenoiser } from '../src/denoiser.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';
import { mulberry32 } from '../vendor/stitch/kernel.mjs';

const m = compileGrammar(obj([{ key: 'k', value: oneOf(['A', 'B']), required: true }, { key: 'v', value: chars('xyz', 1, 3), required: true }, { key: 'o', value: seq([lit('['), rep(oneOf(['1', '2']), 0, 2, ','), lit(']')]), required: false }])).machine;
const SMALL = { d: 4, H: 8, D: 8, win: 1, A: 4 };
// the data: k decides v (A → x…, B → z…), so a learner can beat the gate alone
const texts = []; { const r = mulberry32(5); for (let n = 0; n < 60; n++) { const a = r() < 0.5; const v = (a ? 'x' : 'z').repeat(1 + Math.floor(r() * 3)); texts.push(`{k${a ? 'A' : 'B'},v${v}${r() < 0.5 ? ',o[1]' : ''}}`); } }
const grids = texts.map((t) => tokenize(m, t));

test('the schedule settles a few cells early and all of them at the last step', () => {
  assert.deepEqual([1, 2, 3, 4, 5, 6, 7, 8].map((s) => D.scheduleCount(40, s, 8)), [1, 4, 7, 12, 18, 25, 33, 40]);
  assert.equal(D.scheduleCount(1, 1, 8), 1); assert.equal(D.scheduleCount(5, 9, 8), 5); assert.equal(D.scheduleCount(0, 1, 8), 0); assert.equal(D.scheduleCount(5, 1, 0), 0); assert.equal(D.scheduleCount(-1, 1, 8), 0);
  assert.equal(D.scheduleCount(3, 8, 8), 3); assert.equal(D.scheduleCount(100, 1, 1), 100);
});

test('restrictedProbs is a softmax over the allowed tokens only, with temperature', () => {
  const lg = Float32Array.from([0, 1, 2, 3]), A = Uint8Array.from([1, 0, 1, 0]);
  const p = D.restrictedProbs(lg, 0, 4, A, 0, 1);
  assert.ok(Math.abs(p[0] - 1 / (1 + Math.E ** 2)) < 1e-9); assert.equal(p[1], 0); assert.equal(p[3], 0); assert.ok(Math.abs(p[0] + p[2] - 1) < 1e-12);
  const hot = D.restrictedProbs(lg, 0, 4, A, 0, 2); assert.ok(Math.abs(hot[0] - 1 / (1 + Math.E)) < 1e-9);
  const off = D.restrictedProbs(Float32Array.from([9, 9, 0, 1, 2, 3]), 2, 4, Uint8Array.from([0, 0, 0, 1, 1, 0]), 2, 1); assert.ok(Math.abs(off[1] - 1 / (1 + Math.E)) < 1e-9);
  const flat = D.restrictedProbs(null, 0, 3, Uint8Array.from([1, 1, 0]), 0, 1); assert.deepEqual([...flat], [0.5, 0.5, 0]);
  assert.deepEqual([...D.restrictedProbs(lg, 0, 4, new Uint8Array(4), 0, 1)], [0, 0, 0, 0]);
});

test('gate diffusion: every grid valid, one network call a step, forced cells free, a trace per step', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL }), seen = [];
  const r = await D.diffuseGrids(cpuBackend, net, m, 6, { seed: 3, onStep: (s, cs, ev) => { seen.push([s, cs.filter((c) => c.every((t) => t >= 0)).length, ev.every((e) => e.kind === 'gate')]); } });
  assert.equal(r.grids.length, 6); for (const g of r.grids) assert.ok(accepts(m, g), detokenize(m, g));
  assert.equal(r.stats.forwards, 8); assert.equal(r.stats.steps, 8); assert.ok(r.stats.forced >= 6 * 3, `forced ${r.stats.forced}`); assert.ok(r.stats.gateRemasks >= 0);
  assert.equal(r.trace.length, 8); assert.deepEqual(r.trace.map((t) => t.step), [1, 2, 3, 4, 5, 6, 7, 8]); assert.ok(r.trace[7].grid.every((t) => t >= 0));
  assert.ok(r.trace[0].grid.some((t) => t < 0), 'step 1 leaves cells open');
  for (let s = 1; s < 8; s++) assert.ok(r.trace[s].grid.filter((t) => t >= 0).length >= r.trace[s - 1].grid.filter((t) => t >= 0).length);
  assert.deepEqual(seen.map((x) => x[0]), [1, 2, 3, 4, 5, 6, 7, 8]); assert.equal(seen[7][1], 6); assert.ok(seen.every((x) => x[2]));
  const four = await D.diffuseGrids(cpuBackend, net, m, 2, { seed: 3, steps: 4 }); assert.equal(four.stats.forwards, 4); for (const g of four.grids) assert.ok(accepts(m, g));
  const again = await D.diffuseGrids(cpuBackend, net, m, 6, { seed: 3 }); assert.deepEqual(again.grids, r.grids, 'a seed decides the run');
  const other = await D.diffuseGrids(cpuBackend, net, m, 6, { seed: 4 }); assert.notDeepEqual(other.grids, r.grids);
  const greedy = await D.diffuseGrids(cpuBackend, net, m, 3, { seed: 3, greedy: true }); for (const g of greedy.grids) assert.ok(accepts(m, g));
  assert.deepEqual(greedy.grids[0], greedy.grids[1], 'greedy is the same best grid every time from the same start');
});

test('the gate alone (no network) samples every valid grid, and counts no network call', async () => {
  const r = await D.diffuseGrids(cpuBackend, null, m, 40, { seed: 9 });
  assert.equal(r.stats.forwards, 0); assert.equal(r.stats.gateRemasks, 0);
  for (const g of r.grids) assert.ok(accepts(m, g));
  assert.ok(new Set(r.grids.map((g) => detokenize(m, g))).size > 15);
});

test('the network alone (gate off) is NOT guaranteed: an untrained network writes broken grids', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL });
  const r = await D.diffuseGrids(cpuBackend, net, m, 12, { seed: 2, gate: false });
  assert.equal(r.stats.forwards, 8); assert.equal(r.stats.forced, 0);
  assert.ok(r.grids.every((g) => g.every((t) => t >= 0 && t < m.V)));
  assert.ok(r.grids.filter((g) => accepts(m, g)).length < 12);
});

test('left to right: same gate, one network call per cell with a choice, every grid valid', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL }), calls = [];
  const r = await D.autoregressive(cpuBackend, net, m, 5, { seed: 1, onStep: (i) => { calls.push(i); } });
  for (const g of r.grids) assert.ok(accepts(m, g));
  assert.equal(r.stats.forwards, calls.length); assert.ok(r.stats.forwards > 3 && r.stats.forwards < m.L);
  assert.ok(r.stats.forced > 0); assert.deepEqual(calls, [...calls].sort((a, b) => a - b));
  const one = await D.autoregressive(cpuBackend, net, compileGrammar(seq([lit('a'), lit('b')])).machine, 2, { seed: 1 });
  assert.equal(one.stats.forwards, 0, 'a grammar with no choices needs no network call');
  const again = await D.autoregressive(cpuBackend, net, m, 5, { seed: 1 }); assert.deepEqual(again.grids, r.grids);
});

test('training lowers the loss and beats the gate alone on held-out examples; budgets and stop are honoured', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 7, d: 6, H: 16, D: 16, win: 1, A: 6 });
  const before = await D.heldOut(cpuBackend, net, m, grids.slice(40), { seed: 2 });
  const steps = [];
  const r = await D.train(cpuBackend, net, m, grids.slice(0, 40), { steps: 120, batch: 16, lr: 1e-2, seed: 1, onStep: (s, l) => { steps.push([s, l]); } });
  assert.equal(r.steps, 120); assert.equal(r.curve.length, 120); assert.equal(steps.length, 120); assert.ok(r.seconds >= 0);
  const head = r.curve.slice(0, 10).reduce((a, x) => a + x, 0) / 10, tail = r.curve.slice(-10).reduce((a, x) => a + x, 0) / 10;
  assert.ok(tail < head * 0.7, `loss ${head} → ${tail}`);
  const after = await D.heldOut(cpuBackend, net, m, grids.slice(40), { seed: 2 });
  assert.ok(after.cells > 0 && after.cells === before.cells); assert.ok(after.uniform === before.uniform);
  assert.ok(after.model < after.uniform * 0.7, `${after.model} vs ${after.uniform}`);
  const gateOnly = await D.heldOut(cpuBackend, null, m, grids.slice(40), { seed: 2 }); assert.ok(Math.abs(gateOnly.model - gateOnly.uniform) < 1e-9);
  assert.deepEqual(await D.heldOut(cpuBackend, net, m, [], {}), { model: 0, uniform: 0, cells: 0 });
  let t = 0; const timed = await D.train(cpuBackend, net, m, grids, { steps: 99, seconds: 3, now: () => (t += 1000) }); assert.equal(timed.steps, 2);
  assert.deepEqual(await D.train(cpuBackend, net, m, [], { steps: 5 }), { steps: 0, seconds: 0, curve: [] }); assert.equal((await D.train(cpuBackend, net, m, null, {})).steps, 0);
  let n = 0; const stopped = await D.train(cpuBackend, net, m, grids, { steps: 99, stop: () => ++n > 3 }); assert.equal(stopped.steps, 3);
  const learned = await D.diffuseGrids(cpuBackend, net, m, 30, { seed: 5 }), txt = learned.grids.map((g) => detokenize(m, g));
  const follows = txt.filter((x) => (x.includes('kA') ? /vx+[,}]/.test(x) : /vz+[,}]/.test(x))).length;
  assert.ok(follows >= 20, `${follows} of 30 follow the rule the data carries`);
});

test('one training step: the score covers only masked cells with a real choice', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 7, ...SMALL });
  const forcedOnly = compileGrammar(seq([lit('a'), lit('b')])).machine, tiny = makeDenoiser({ V: forcedOnly.V, L: forcedOnly.L, seed: 1, ...SMALL });
  assert.equal(await D.trainStep(cpuBackend, tiny, forcedOnly, [tokenize(forcedOnly, 'ab')], mulberry32(1), 1, {}), 0);
  const l = await D.trainStep(cpuBackend, net, m, grids, mulberry32(3), 1, { batch: 8 });
  assert.ok(l > 0.2 && l < 5, `loss ${l}`);
  const lost = { name: 'gpu', async gemm() { throw Object.assign(new Error('device lost'), { fatal: true }); } };
  await assert.rejects(D.trainStep(lost, net, m, grids, mulberry32(3), 1, {}), /device lost/);
  await assert.rejects(D.diffuseGrids(lost, net, m, 2, {}), /device lost/);
  await assert.rejects(D.autoregressive(lost, net, m, 2, {}), /device lost/);
  const plain = { name: 'x', async gemm() { throw new Error('nope'); } };
  await assert.rejects(D.diffuseGrids(plain, net, m, 2, {}), /could not run/);
  await assert.rejects(D.autoregressive(plain, net, m, 2, {}), /could not run/);
  await assert.rejects(D.trainStep(plain, net, m, grids, mulberry32(3), 1, {}), /could not run/);
  const A = allowed(m, new Int32Array(m.L).fill(-1)); assert.ok(A.some((x) => x === 1));
});

// the sealed code's exact behaviour on fixed seeds (written from the sealed commit): any change to sampling, scheduling,
// counting or training shows here, not only a change that breaks validity
const GOLD = {"d":{"t":["{kA,vzzy,o[1,1]}","{kA,vxxz,o[1,1]}","{kA,vxz,o[1,1]}","{kA,vxxx,o[2,1]}","{kA,vzyx,o[1,2]}"],"s":{"forwards":8,"gateRemasks":156,"forced":30,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"},"tr":[[4,10],[5,6],[9,7],[10,4],[11,3],[13,2],[13,0],[13,0]]},"d2":{"t":["{kA,vxxy,o[1,1]}","{kA,vxzz,o[2,1]}","{kA,vxzz,o[1,1]}","{kA,vzzy,o[1,1]}"],"s":{"forwards":5,"gateRemasks":100,"forced":24,"steps":5,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"a":{"t":["{kA,vxx,o[1]}","{kA,vyxx,o[]}","{kA,vz,o[1,1]}","{kB,vx,o[2,1]}","{kB,vz,o[]}"],"s":{"forwards":6,"forced":37}},"a2":{"t":["{kA,vx,o[1]}","{kA,vz,o[]}","{kA,vyy,o[]}"],"s":{"forwards":5,"forced":25}},"g":{"t":["{kB,vyx,o[2]}","{kB,vzzy,o[1,2]}","{kA,vzyx,o[2,1]}","{kB,vxz,o[1,1]}","{kA,vzz,o[1,1]}"],"s":{"forwards":0,"gateRemasks":0,"forced":29,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"u":{"t":[[3,9,8,3,8,8,6,3,8,4,13,8,9],[3,8,3,8,6,3,10,9,11,6,8,3,9],[8,3,8,3,10,8,8,8,9,12,3,4,5],[3,7,7,8,3,4,3,3,9,3,1,11,3]],"s":{"forwards":8,"gateRemasks":0,"forced":0,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"gr":{"t":["{kA,vxxy,o[1,1]}","{kA,vxxy,o[1,1]}"],"s":{"forwards":8,"gateRemasks":64,"forced":12,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"step":1.3390703640485058,"curve":[1.490428342551167,1.2294377299451629,1.1922076692005963,1.16274099761625,1.077505836278489,1.038445040434938,1.26652321163339,1.2431257678111693,1.2621697632476985,1.254449631806474,1.0088602872313954,1.2094429023828406,1.1647684455411778,0.8919114242557228,1.085236758958869,0.9210753121112921,0.9713196592881426,1.178598645816465,1.2232145350299282,1.0728077419485,0.9470922252863667,0.9034741575232343,0.8436973500742863,0.7406244860566699,0.8003991066578153],"h":{"model":0.9400562551002295,"uniform":0.994573516050245,"cells":43},"h2":{"model":0.8230898215769297,"uniform":0.9656287526795139,"cells":24}};
test('golden: every mode is exactly reproducible from its seed', async () => {
  const T = (r) => r.grids.map((g) => detokenize(m, g)), near = (a, b, tol = 1e-5) => assert.ok(Math.abs(a - b) <= tol * (1 + Math.abs(b)), `${a} vs ${b}`);
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL });
  const d = await D.diffuseGrids(cpuBackend, net, m, 5, { seed: 3 });
  assert.deepEqual(T(d), GOLD.d.t); assert.deepEqual(d.stats, GOLD.d.s); assert.deepEqual(d.trace.map((x) => [x.grid.filter((v) => v >= 0).length, x.events.length]), GOLD.d.tr);
  const d2 = await D.diffuseGrids(cpuBackend, net, m, 4, { seed: 8, temp: 0.5, steps: 5 }); assert.deepEqual(T(d2), GOLD.d2.t); assert.deepEqual(d2.stats, GOLD.d2.s);
  const a = await D.autoregressive(cpuBackend, net, m, 5, { seed: 1 }); assert.deepEqual(T(a), GOLD.a.t); assert.deepEqual(a.stats, GOLD.a.s);
  const a2 = await D.autoregressive(cpuBackend, net, m, 3, { seed: 2, temp: 0.5 }); assert.deepEqual(T(a2), GOLD.a2.t); assert.deepEqual(a2.stats, GOLD.a2.s);
  const g = await D.diffuseGrids(cpuBackend, null, m, 5, { seed: 9 }); assert.deepEqual(T(g), GOLD.g.t); assert.deepEqual(g.stats, GOLD.g.s);
  const u = await D.diffuseGrids(cpuBackend, net, m, 4, { seed: 2, gate: false }); assert.deepEqual(u.grids.map((x) => Array.from(x)), GOLD.u.t); assert.deepEqual(u.stats, GOLD.u.s);
  const gr = await D.diffuseGrids(cpuBackend, net, m, 2, { seed: 3, greedy: true }); assert.deepEqual(T(gr), GOLD.gr.t); assert.deepEqual(gr.stats, GOLD.gr.s);
  const n2 = makeDenoiser({ V: m.V, L: m.L, seed: 7, ...SMALL });
  near(await D.trainStep(cpuBackend, n2, m, grids, mulberry32(3), 1, { batch: 8 }), GOLD.step);
  const tr = await D.train(cpuBackend, n2, m, grids.slice(0, 40), { steps: 25, batch: 8, lr: 1e-2, seed: 1 });
  assert.equal(tr.curve.length, GOLD.curve.length); tr.curve.forEach((x, i) => near(x, GOLD.curve[i], 1e-4));
  const h = await D.heldOut(cpuBackend, n2, m, grids.slice(40), { seed: 2 }); near(h.model, GOLD.h.model, 1e-4); near(h.uniform, GOLD.h.uniform); assert.equal(h.cells, GOLD.h.cells);
  const h2 = await D.heldOut(cpuBackend, n2, m, grids.slice(40), { seed: 2, rate: 0.3 }); near(h2.model, GOLD.h2.model, 1e-4); near(h2.uniform, GOLD.h2.uniform); assert.equal(h2.cells, GOLD.h2.cells);
});

// a network whose MASK and PAD embeddings sit far apart, so feeding a cell as the wrong one changes what is minted
const GOLD2 = {"d":{"t":["{kB,vzyx,o[]}","{kB,vz,o[]}","{kB,vz,o[]}","{kB,vy}","{kB,vy,o[]}","{kB,vxzy,o[1]}","{kB,vyxx,o[2]}","{kB,vyyy,o[2,1]}"],"s":{"forwards":8,"gateRemasks":303,"forced":57,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"a":{"t":["{kB,vy}","{kA,vy}","{kB,vy}","{kA,vy}","{kB,vy}","{kA,vy}","{kA,vy}","{kB,vy}"],"s":{"forwards":3,"forced":80}}};
test('golden: what each cell is shown (token, PAD or MASK) decides the result', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 5, d: 4, H: 8, D: 8, win: 1, A: 4 });
  for (let j = 0; j < 4; j++) { net.E.E[m.V * 4 + j] = 6; net.E.E[0 * 4 + j] = -6; }
  for (let q = 0; q < net.Wo.W.length; q++) net.Wo.W[q] *= 8;
  const T = (r) => r.grids.map((g) => detokenize(m, g));
  const d = await D.diffuseGrids(cpuBackend, net, m, 8, { seed: 4 }); assert.deepEqual(T(d), GOLD2.d.t); assert.deepEqual(d.stats, GOLD2.d.s);
  const a = await D.autoregressive(cpuBackend, net, m, 8, { seed: 6 }); assert.deepEqual(T(a), GOLD2.a.t); assert.deepEqual(a.stats, GOLD2.a.s);
});

// a network that rates PAD above everything: the gate must re-mask it wherever it cannot go, and the count is exact
const GOLD3 = {"d":{"t":["{kA,vy}","{kB,vz}","{kA,vx}","{kB,vy}","{kB,vy}","{kA,vy}","{kA,vy}","{kA,vy}"],"s":{"forwards":8,"gateRemasks":123,"forced":65,"steps":8,"batchDraws":0,"drawFallbacks":0,"draw":"cpu"}},"a":{"t":["{kB,vy}","{kA,vy}","{kB,vy}","{kA,vy}","{kB,vy,o[2,2]}","{kA,vy}","{kA,vy}","{kB,vy}"],"s":{"forwards":6,"forced":77}}};
test('golden: the gate re-masks a favoured but forbidden token, counted exactly', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 5, d: 4, H: 8, D: 8, win: 1, A: 4 });
  for (let j = 0; j < 4; j++) { net.E.E[m.V * 4 + j] = 6; net.E.E[0 * 4 + j] = -6; }
  net.Wo.b[0] = 50;
  const T = (r) => r.grids.map((g) => detokenize(m, g));
  const d = await D.diffuseGrids(cpuBackend, net, m, 8, { seed: 4 }); assert.deepEqual(T(d), GOLD3.d.t); assert.deepEqual(d.stats, GOLD3.d.s);
  const a = await D.autoregressive(cpuBackend, net, m, 8, { seed: 6 }); assert.deepEqual(T(a), GOLD3.a.t); assert.deepEqual(a.stats, GOLD3.a.s);
});

import { drawRef } from '../src/draw.mjs';
test('the batched lattice draw (a backend\'s draw): used when offered, every grid re-checked, a bad grid drawn again on the CPU', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL }); let calls = 0;
  const be = { ...cpuBackend, draw: async (...a) => { calls++; return drawRef(...a); } };
  const r = await D.diffuseGrids(be, net, m, 6, { seed: 3 });
  assert.equal(calls, 8); assert.equal(r.stats.draw, 'batch'); assert.equal(r.stats.batchDraws, 8); assert.equal(r.stats.drawFallbacks, 0); assert.equal(r.stats.forwards, 8);
  for (const g of r.grids) assert.ok(accepts(m, g));
  assert.deepEqual((await D.diffuseGrids(be, net, m, 6, { seed: 3 })).grids, r.grids, 'a seed decides it');
  const cpu = await D.diffuseGrids(be, net, m, 6, { seed: 3, gpuDraw: false }); assert.equal(cpu.stats.draw, 'cpu'); assert.equal(cpu.stats.batchDraws, 0); assert.equal(calls, 16);
  const plain = await D.diffuseGrids(cpuBackend, net, m, 2, { seed: 3 }); assert.equal(plain.stats.draw, 'cpu');
  const greedy = await D.diffuseGrids(be, net, m, 2, { seed: 3, greedy: true }); assert.equal(greedy.stats.draw, 'cpu'); assert.equal(calls, 16);
  const off = await D.diffuseGrids(be, net, m, 2, { seed: 3, gate: false }); assert.equal(off.stats.draw, 'cpu'); assert.equal(calls, 16);
  // the gate alone through the batch: zero logits, still every grid valid
  const alone = await D.diffuseGrids(be, null, m, 8, { seed: 5 }); assert.equal(alone.stats.draw, 'batch'); assert.equal(alone.stats.forwards, 0); assert.equal(alone.stats.gateRemasks, 0); for (const g of alone.grids) assert.ok(accepts(m, g));
  // a backend that returns broken grids, nulls, grids that ignore the committed cells, or nothing: every one is redrawn here
  const tok = (g) => Int32Array.from(g);
  for (const lie of [(o) => o.map((x) => ({ ...x, grid: tok(x.grid).fill(0) })), (o) => o.map(() => null), () => null, (o) => o.map((x) => ({ ...x, grid: tok(x.grid).map((t, i) => (i === 0 ? t : t)) }))]) {
    let first = true;
    const liar = { ...cpuBackend, draw: async (mm, commits, ...rest) => { const o = drawRef(mm, commits, ...rest); if (first) { first = false; return o; } return lie(o); } };
    const x = await D.diffuseGrids(liar, net, m, 4, { seed: 7 });
    for (const g of x.grids) assert.ok(accepts(m, g));
  }
  const nulls = { ...cpuBackend, draw: async (mm, commits) => commits.map(() => null) };
  const y = await D.diffuseGrids(nulls, net, m, 3, { seed: 1 }); assert.ok(y.stats.drawFallbacks >= 3 && y.stats.drawFallbacks <= 24); assert.equal(y.stats.batchDraws, 8); for (const g of y.grids) assert.ok(accepts(m, g));
  // a grid valid on its own but against the committed cells: redrawn
  const k1 = tokenize(m, '{kA,vx}'), k2 = tokenize(m, '{kB,vz}');
  const contrary = { ...cpuBackend, draw: async (mm, commits, ...rest) => drawRef(mm, commits, ...rest).map((x, r) => (x && commits[r].some((t) => t >= 0) ? { ...x, grid: commits[r][2] === k1[2] ? k2 : k1 } : x)) };
  const z = await D.diffuseGrids(contrary, net, m, 4, { seed: 2 }); assert.ok(z.stats.drawFallbacks > 0); for (const g of z.grids) assert.ok(accepts(m, g));
  // the network's favourite forbidden by the gate is counted, and the first grid's trace records it
  const big = { ...cpuBackend, draw: async (...a) => drawRef(...a) };
  const tr = await D.diffuseGrids(big, net, m, 3, { seed: 9 }), tc = await D.diffuseGrids(cpuBackend, net, m, 3, { seed: 9 });
  assert.ok(tr.stats.gateRemasks > 0 && tc.stats.gateRemasks > 0, 'an untrained network often wants what the gate forbids');
  assert.equal(tr.trace.reduce((a, t) => a + t.events.length, 0) > 0, true);
  for (const t of tr.trace) for (const e of t.events) { assert.equal(e.kind, 'gate'); assert.ok(e.cell >= 0 && e.cell < m.L && e.token >= 0 && e.token < m.V); }
});

// golden for the batched path: the same sampler with the reference draw as the backend's draw, recorded from the sealed code
import { readFileSync as readGold } from 'node:fs';
test('golden: the batched draw path is exactly reproducible (grids, stats, the trace and its events)', async () => {
  const G = JSON.parse(readGold(new URL('./diffuse.batch.golden.json', import.meta.url), 'utf8'));
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL }), be = { ...cpuBackend, draw: async (...a) => drawRef(...a) };
  const T = (r) => r.grids.map((g) => Array.from(g));
  const a = await D.diffuseGrids(be, net, m, 6, { seed: 3, temp: 0.5 }), b = await D.diffuseGrids(be, null, m, 4, { seed: 9 }), c = await D.diffuseGrids(be, net, m, 4, { seed: 8, steps: 5 });
  assert.deepEqual(T(a), G.a.t); assert.deepEqual(a.stats, G.a.s); assert.deepEqual(a.trace.map((x) => [Array.from(x.grid), x.events]), G.a.tr);
  assert.deepEqual(T(b), G.b.t); assert.deepEqual(b.stats, G.b.s); assert.equal(b.stats.drawFallbacks, 0, 'the gate alone goes through the batch with zero logits');
  assert.deepEqual(T(c), G.c.t); assert.deepEqual(c.stats, G.c.s);
});

test('batched path: a remask event names the network\'s first favourite, only for the first grid; a committed PAD is held', async () => {
  const L = m.L, V = m.V, net = makeDenoiser({ V, L, seed: 4, ...SMALL });
  // a draw that reports every open cell of grid 1 (not grid 0) as a forbidden favourite
  const second = { ...cpuBackend, draw: async (...a) => drawRef(...a).map((x, r) => x && { ...x, bad: x.bad.map(() => (r === 1 ? 1 : 0)) }) };
  const r1 = await D.diffuseGrids(second, net, m, 2, { seed: 5 });
  assert.ok(r1.stats.gateRemasks > 0); assert.equal(r1.trace.reduce((s, t) => s + t.events.length, 0), 0, 'events are grid 0\'s only');
  // grid 0's favourites: tied logits, and a huge logit on the NEXT cell's first token (which must never be read)
  const tied = { ...cpuBackend, gemm: cpuBackend.gemm, draw: async (...a) => drawRef(...a).map((x, r) => x && { ...x, bad: x.bad.map(() => (r === 0 ? 1 : 0)) }) };
  const rt = await D.diffuseGrids(tied, net, m, 1, { seed: 6, steps: 2 });
  for (const t of rt.trace) for (const e of t.events) { assert.ok(e.token >= 0 && e.token < V); }
  // a committed PAD cell: a backend grid that disagrees with it is not used
  const pad = m.L - 1, padFirst = { ...cpuBackend, draw: async (mm, commits, ...rest) => drawRef(mm, commits, ...rest).map((x, r) => { if (!x || commits[r][pad] !== 0) return x; const g = Int32Array.from(x.grid); g[pad] = 1; return { ...x, grid: g }; }) };
  const rp = await D.diffuseGrids(padFirst, net, m, 4, { seed: 7 }); for (const g of rp.grids) assert.ok(accepts(m, g));
  // the forced flag and the confidence come from the draw: a cell the draw says has one choice is filled free
  const one = { ...cpuBackend, draw: async (...a) => drawRef(...a).map((x) => x && { ...x, choices: x.choices.map(() => 1) }) };
  const r2 = await D.diffuseGrids(one, net, m, 2, { seed: 5 }); assert.equal(r2.stats.forced, r2.grids.length * m.L, 'every cell filled free in the first step');
  const low = { ...cpuBackend, draw: async (...a) => drawRef(...a).map((x) => x && { ...x, conf: x.conf.map((v, i) => (i === 3 ? 0.999 : 0.001)) }) };
  const r3 = await D.diffuseGrids(low, net, m, 1, { seed: 5 }); const open3 = r3.trace[0].grid; assert.ok(open3[3] >= 0, 'the surest open cell is committed first');
});

test('argmax for a remask event: the first of tied favourites, never past the cell', async () => {
  const L = m.L, V = m.V;
  // a network stand-in whose logits are all tied, except the next cell's first token, which is huge
  const fakeNet = makeDenoiser({ V, L, seed: 1, ...SMALL });
  const be = { ...cpuBackend, draw: async (mm, commits, logits, ...rest) => { for (let q = 0; q < logits.length; q++) logits[q] = (q % V === 0 && Math.floor(q / V) % L === 1) ? 1000 : 0; return drawRef(mm, commits, logits, ...rest).map((x, r) => x && { ...x, bad: x.bad.map((b, i) => (r === 0 && i === 0 ? 1 : 0)) }); } };
  const r = await D.diffuseGrids(be, fakeNet, m, 1, { seed: 2, steps: 1 });
  const ev = r.trace[0].events; assert.equal(ev.length, 1); assert.equal(ev[0].cell, 0); assert.equal(ev[0].token, 0, 'all tied: the first token is the favourite, and cell 1\'s token 0 is never read');
});

test('batched path: a valid grid that ignores a committed PAD cell is not used', async () => {
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 4, ...SMALL }), full = tokenize(m, '{kA,vxyz,o[1,2]}');
  assert.ok(full && full[m.L - 1] !== 0 && accepts(m, full), 'a whole that fills every cell');
  // the backend hands back that full-length whole whenever the last cell is committed to PAD
  const liar = { ...cpuBackend, draw: async (mm, commits, ...rest) => drawRef(mm, commits, ...rest).map((x, r) => (x && commits[r][m.L - 1] === 0 ? { ...x, grid: Int32Array.from(full) } : x)) };
  let saw = 0;
  const r = await D.diffuseGrids(liar, net, m, 6, { seed: 11, onStep: (s, commits) => { saw += commits.filter((c) => c[m.L - 1] === 0).length; } });
  assert.ok(saw > 0, 'some grid committed its last cell to PAD');
  assert.ok(r.stats.drawFallbacks > 0, 'and the backend\'s disagreeing grid was drawn again on the CPU');
  for (const g of r.grids) assert.ok(accepts(m, g));
});
