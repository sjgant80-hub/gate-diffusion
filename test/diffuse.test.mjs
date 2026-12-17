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
