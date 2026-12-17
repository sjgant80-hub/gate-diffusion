import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';
import { PROTOCOL2, runReal, runTiny, shuffleOf } from '../src/protocol2.mjs';
import { PROTOCOL } from '../src/protocol.mjs';
import { drawRef } from '../src/draw.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';

const eq = (a, b, m) => assert.ok(Object.is(a, b), m || `got ${typeof a === 'object' && a ? 'an object' : String(a).slice(0, 80)}, expected ${String(b).slice(0, 80)}`);
const deq = (a, b, m) => assert.ok(isDeepStrictEqual(a, b), m || 'not deep-equal');
const be = { ...cpuBackend, draw: async (...a) => drawRef(...a) };
const FAST = { trainMax: 24, heldOutMax: 6, mint: 3, trainStepsMax: 2, batch: 4, timingReps: 3, steps: 4 };
// a small real-shaped corpus: compose services
const schema = { type: 'object', properties: { image: { enum: ['postgres', 'redis'] }, ports: { type: 'array', items: { enum: ['5432:5432', '6379:6379', '80:80'] }, minItems: 1, maxItems: 1 } }, required: ['image'] };
const rec = (i) => JSON.stringify(i % 3 === 0 ? { image: 'postgres', ports: ['5432:5432'] } : i % 3 === 1 ? { image: 'redis', ports: ['6379:6379'] } : { image: i % 2 ? 'redis' : 'postgres' });
const doc = { schema, train: Array.from({ length: 30 }, (_, i) => rec(i)).filter((x, i, a) => a.indexOf(x) === i).concat(Array.from({ length: 27 }, (_, i) => JSON.stringify({ image: 'redis', ports: [['80:80', '6379:6379', '5432:5432'][i % 3]] })).slice(0, 1)), heldOut: [JSON.stringify({ image: 'postgres', ports: ['80:80'] }), JSON.stringify({ image: 'redis' })] };

test('the sealed plan is fixed', () => {
  deq(PROTOCOL2.presets, ['npm', 'pyproject', 'compose', 'js']); deq(PROTOCOL2.seeds, [101, 202, 303]); deq(PROTOCOL2.strangers, ['healthcheck', 'build', 'functions']);
  eq(PROTOCOL2.v, 'gate-diffusion-protocol/2'); eq(PROTOCOL2.trainMax, 2000); eq(PROTOCOL2.heldOutMax, 200); eq(PROTOCOL2.tinyPool, 40); eq(PROTOCOL2.tinySeed, 101);
  eq(PROTOCOL2.mint, 32); eq(PROTOCOL2.steps, 8); eq(PROTOCOL2.trainStepsMax, 400); eq(PROTOCOL2.batch, 32); eq(PROTOCOL2.lr, 3e-3); eq(PROTOCOL2.timingReps, 3); eq(PROTOCOL2.temp, 0.5);
  eq(PROTOCOL2.strangerSeconds, 60); eq(PROTOCOL2.strangerHeldOut, 100); eq(PROTOCOL2.quietLoad, 35);
  deq(PROTOCOL2.frozen, { presets: PROTOCOL.presets, seeds: PROTOCOL.seeds });
  assert.ok(Object.isFrozen(PROTOCOL2) && Object.isFrozen(PROTOCOL2.frozen));
  // round 1's network and budget are unchanged: the substrate change is the input
  eq(PROTOCOL2.trainStepsMax, PROTOCOL.trainStepsMax); eq(PROTOCOL2.batch, PROTOCOL.batch); eq(PROTOCOL2.lr, PROTOCOL.lr); eq(PROTOCOL2.temp, PROTOCOL.temp); eq(PROTOCOL2.steps, PROTOCOL.steps);
});

test('shuffleOf: a seeded permutation', () => {
  const a = Array.from({ length: 50 }, (_, i) => i), s = shuffleOf(a, 7);
  deq([...s].sort((x, y) => x - y), a); assert.notDeepEqual(s, a); deq(shuffleOf(a, 7), s); assert.notDeepEqual(shuffleOf(a, 8), s); deq(a, Array.from({ length: 50 }, (_, i) => i), 'the input is untouched');
  deq(shuffleOf(null, 1), []); deq(shuffleOf([1], 0), [1]); deq(shuffleOf([1, 2], 0), shuffleOf([1, 2], 1));
});

test('runReal: every mode, judged, the GPU-draw and CPU-draw diffusion timed apart, the trace and the network on the first seed', async () => {
  const id = 'compose', r = await runReal(be, id, 101, doc, { ...FAST, keepModels: true });
  assert.ok(!r.error, r.error);
  eq(r.id, id); eq(r.seed, 101); eq(r.trained, doc.train.length); eq(r.heldOutN, 2); eq(r.gpuDraw, true); assert.ok(r.L > 5 && r.S > 3 && r.V > 4);
  eq(r.train.steps, 2); assert.ok(r.train.first > 0); assert.ok(r.heldOut.uniform > 0 && r.heldOut.cells > 0);
  for (const k of ['diffusion', 'diffusionCpu', 'autoregressive']) { eq(r[k].n, 9, k); eq(r[k].valid, 9, k); eq(r[k].runs.length, 3, k); eq(r[k].ms, [...r[k].runs].sort((x, y) => x - y)[1], `${k} keeps the median`); }
  eq(r.diffusion.draw, 'batch'); eq(r.diffusion.drawFallbacks, 0); eq(r.diffusionCpu.draw, 'cpu'); eq(r.diffusion.forwards, 4); eq(r.diffusionCpu.forwards, 4); assert.ok(r.autoregressive.forwards >= 1);
  eq(r.gateOnly.n, 3); eq(r.gateOnly.valid, 3); eq(r.networkOnly.n, 3); assert.ok(r.networkOnly.valid <= 3);
  assert.ok(r.diffusion.novel >= 0 && r.diffusion.novel <= 9 && r.diffusionCpu.novel <= 9);
  eq(r.samples.length, 3); eq(r.trace.steps.length, 4); eq(r.trace.tokens.length, r.V); assert.ok(r.model && r.model.cfg.L === r.L);
  assert.ok(r.dataRule === null || (r.dataRule >= 0 && r.dataRule <= 1)); eq(r.heldOutRule, 0, 'postgres on port 80 breaks the port rule (the other record has no rule)');
  const two = await runReal(be, id, 202, doc, FAST); eq(two.trace, undefined); eq(two.model, undefined);
  const plain = await runReal(be, id, 101, doc, FAST); eq(plain.model, undefined); assert.ok(plain.trace);
  const cpu = await runReal(cpuBackend, id, 202, doc, { ...FAST, timingReps: 1 }); eq(cpu.gpuDraw, false); eq(cpu.diffusion.draw, 'cpu'); eq(cpu.diffusion.runs.length, 1);
  const cap = await runReal(be, id, 202, doc, { ...FAST, trainMax: 2, heldOutMax: 1, timingReps: 1 }); eq(cap.trained, 2); eq(cap.heldOutN, 1);
});

test('runReal and runTiny refuse what they cannot run, recording the error', async () => {
  deq(await runReal(be, 'compose', 101, { ...doc, train: [] }, FAST), { id: 'compose', seed: 101, error: 'no examples to train on' });
  deq(await runReal(be, 'compose', 101, null, FAST), { id: 'compose', seed: 101, error: 'no examples to train on' });
  deq(await runReal(be, 'nope', 101, doc, FAST), { id: 'nope', seed: 101, error: 'no preset nope' });
  deq(await runReal(be, 'compose', 101, { train: doc.train, heldOut: [] }, FAST), { id: 'compose', seed: 101, error: 'no corpus' });
  deq(await runReal(be, 'compose', 101, { ...doc, heldOut: 'x' }, FAST), { id: 'compose', seed: 101, error: 'no corpus' });
  deq(await runReal(be, 'compose', 101, { ...doc, schema: { type: 'nope' } }, FAST), { id: 'compose', seed: 101, error: '$: give a type (string, integer, number, boolean, null, array, object) or an enum' });
  deq(await runReal(be, 'compose', 101, { ...doc, train: [...doc.train, '{"image":"nginx"}'] }, FAST), { id: 'compose', seed: 101, error: '1 corpus records do not fit the schema' });
  deq(await runTiny(be, 'compose', { ...doc, train: [] }, FAST), { id: 'compose', seed: 101, tiny: true, error: 'no examples to train on' });
  deq(await runTiny(be, 'compose', { ...doc, train: ['{"image":"x"}'] }, FAST), { id: 'compose', seed: 101, tiny: true, error: '1 corpus records do not fit the schema' });
});

test('runTiny: the same schema, the same budget, 40 real examples', async () => {
  const r = await runTiny(be, 'compose', doc, { ...FAST, tinyPool: 3 });
  eq(r.id, 'compose'); eq(r.tiny, true); eq(r.seed, 101); eq(r.trained, 3); eq(r.heldOutN, 2); eq(r.train.steps, 2);
  eq(r.diffusion.n, 3); eq(r.diffusion.valid, 3); eq(r.gateOnly.n, 3); eq(r.gateOnly.valid, 3); eq(r.samples.length, 3);
  assert.ok(r.heldOut.uniform > 0); assert.ok(r.diffusion.novel >= 0 && r.diffusion.novel <= 3);
  const d = await runTiny(be, 'compose', doc, FAST); eq(d.trained, doc.train.length < 40 ? doc.train.length : 40);
  const s = await runTiny(be, 'compose', doc, { ...FAST, tinySeed: 7, tinyPool: 3 }); eq(s.seed, 7);
});

// golden: a whole unit's record (every number but wall-clock), recorded from the sealed code: each mode's seed shows here
import { readFileSync } from 'node:fs';
test('golden: runReal and runTiny reproduce their sealed records, every mode on its own seed', async () => {
  const G = JSON.parse(readFileSync(new URL('./protocol2.golden.json', import.meta.url), 'utf8'));
  const F = { trainMax: 24, heldOutMax: 6, mint: 8, trainStepsMax: 60, batch: 4, timingReps: 3, steps: 4 };
  const strip = (r) => JSON.parse(JSON.stringify(r, (k, v) => (k === 'ms' || k === 'runs' || k === 'seconds' || k === 'model' ? undefined : v)));
  deq(strip(await runReal(be, 'compose', 101, doc, F)), G.real, 'runReal');
  deq(strip(await runTiny(be, 'compose', doc, { ...F, tinyPool: 3 })), G.tiny, 'runTiny');
  deq(shuffleOf(Array.from({ length: 10 }, (_, i) => i), 7), G.shuffle);
  const r = await runReal(be, 'compose', 101, doc, F); assert.ok(r.trace.steps.reduce((a, s) => a + s.gate, 0) > 0, 'the trace counts the gate\'s remasks');
});

test('a corpus record that reads as two examples is refused, not misaligned', async () => {
  const two = { ...doc, train: [...doc.train.slice(0, 3), `${doc.train[0]}\n${doc.train[1]}`] };
  deq(await runReal(be, 'compose', 101, two, FAST), { id: 'compose', seed: 101, error: '0 corpus records do not fit the schema' });
});

test('golden: runTiny on a barely trained network (its minting seed shows in its samples)', async () => {
  const G = JSON.parse(readFileSync(new URL('./protocol2.golden.json', import.meta.url), 'utf8'));
  const strip = (r) => JSON.parse(JSON.stringify(r, (k, v) => (k === 'ms' || k === 'runs' || k === 'seconds' || k === 'model' ? undefined : v)));
  deq(strip(await runTiny(be, 'compose', doc, { trainMax: 24, heldOutMax: 6, mint: 8, trainStepsMax: 3, batch: 4, timingReps: 3, steps: 4, tinyPool: 6 })), G.tiny2);
});
