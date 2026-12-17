import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';
// comparisons that never build a printed diff: a mutant that returns a whole network or record instead of null fails
// here at once, instead of asking the assertion library to diff megabytes of it
const eq = (a, b, m) => assert.ok(Object.is(a, b), m || `got ${typeof a === 'object' && a ? 'an object' : String(a).slice(0, 80)}, expected ${String(b).slice(0, 80)}`);
const deq = (a, b, m) => assert.ok(isDeepStrictEqual(a, b), m || 'not deep-equal');
import { PROTOCOL, runPreset, runStranger, runAll } from '../src/protocol.mjs';
import { verdicts } from '../src/claims.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';

const FAST = { trainExamples: 30, heldOutExamples: 10, mint: 3, trainStepsMax: 2, trainSeconds: 60, batch: 4, strangerHeldOut: 5, timingReps: 1 };

test('the sealed plan is fixed', () => {
  deq(PROTOCOL.presets, ['package', 'service', 'code', 'dotcube']); deq(PROTOCOL.seeds, [101, 202, 303]);
  eq(PROTOCOL.steps, 8); eq(PROTOCOL.mint, 32); eq(PROTOCOL.strangerSeconds, 60); eq(PROTOCOL.trainExamples, 500); eq(PROTOCOL.heldOutExamples, 100); eq(PROTOCOL.timingReps, 3); eq(PROTOCOL.trainStepsMax, 400); eq(PROTOCOL.temp, 0.5); eq(PROTOCOL.trainSeconds, null);
  assert.ok(Object.isFrozen(PROTOCOL));
});

test('runPreset records every mode, judged independently, with a trace and (when asked) the network', async () => {
  const r = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202], keepModels: true, steps: 4, timingReps: 3 });
  eq(r.id, 'service'); eq(r.seed, 101); eq(r.examples, 40); eq(r.rejected, 0); assert.ok(r.L > 10 && r.S > 10 && r.E > r.S && r.V > 10);
  eq(r.train.steps, 2); assert.ok(r.train.first > 0 && r.train.last > 0);
  assert.ok(r.heldOut.uniform > 0 && r.heldOut.model > 0 && r.heldOut.cells > 0);
  for (const k of ['diffusion', 'autoregressive']) { eq(r[k].n, 9, k); eq(r[k].valid, 9, k); eq(r[k].runs.length, 3); eq(r[k].ms, [...r[k].runs].sort((x, y) => x - y)[1], `${k} keeps the median`); }
  eq(r.gateOnly.n, 3); eq(r.gateOnly.valid, 3);
  eq(r.diffusion.forwards, 4); assert.ok(r.autoregressive.forwards > 4); assert.ok(r.diffusion.ms >= 0 && r.autoregressive.ms >= 0);
  eq(r.networkOnly.n, 3); assert.ok(r.networkOnly.valid <= 3); assert.ok(r.diffusion.novel >= 0 && r.diffusion.novel <= 9);
  eq(r.dataRule, 1); eq(r.samples.length, 3);
  eq(r.trace.steps.length, 4); eq(r.trace.tokens.length, r.V); eq(r.trace.steps[3].grid.length, r.L);
  assert.ok(r.model && r.model.cfg.L === r.L);
  const second = await runPreset(cpuBackend, 'service', 202, { ...FAST, seeds: [101, 202] });
  eq(second.trace, undefined); eq(second.model, undefined);
  const plain = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202] }); eq(plain.model, undefined); assert.ok(plain.trace);
  const bad = await runPreset(cpuBackend, 'service', 101, { ...FAST, trainExamples: 0, heldOutExamples: 0 }); deq(bad, { id: 'service', seed: 101, error: 'no examples to train on' });
});

test('runStranger: the stranger\'s own schema, or none, inside its training budget', async () => {
  const set = { name: 'mini', kind: 'json', source: '', examples: Array.from({ length: 20 }, (_, i) => JSON.stringify({ a: i % 3 === 0 ? 'x' : 'y', n: i % 5 })).join('\n') };
  const r = await runStranger(cpuBackend, set, 7, FAST);
  eq(r.name, 'mini'); eq(r.inferred, true); eq(r.examples, 20); eq(r.rejected, 0);
  eq(r.train.steps, 2); assert.ok(r.train.seconds <= 60); eq(r.diffusion.n, 3); eq(r.diffusion.valid, 3);
  assert.ok(r.heldOut.uniform > 0); assert.ok(r.wallSeconds >= r.train.seconds); eq(r.samples.length, 3);
  const own = await runStranger(cpuBackend, { ...set, source: '{"type":"object","properties":{"a":{"enum":["x","y"]},"n":{"type":"integer","minimum":0,"maximum":4}},"required":["a","n"]}' }, 7, FAST);
  eq(own.inferred, false); eq(own.diffusion.valid, 3);
  const tpl = await runStranger(cpuBackend, { name: 't', kind: 'template', source: 'SET {{ident:1-4}} = {{int:0-9}};', examples: Array.from({ length: 12 }, (_, i) => `SET v${i % 3} = ${i % 10};`).join('\n') }, 7, FAST);
  eq(tpl.inferred, false); eq(tpl.diffusion.valid, 3);
  const broken = await runStranger(cpuBackend, { name: 'b', kind: 'json', source: '{nope', examples: '' }, 7, FAST);
  deq(broken, { name: 'b', error: 'the schema is not valid JSON' });
  deq(await runStranger(cpuBackend, { ...set, examples: set.examples.split('\n').slice(0, 5).join('\n') }, 7, FAST), { name: 'mini', error: 'no examples to train on' });
  const budget = await runStranger(cpuBackend, set, 7, { ...FAST, trainStepsMax: 1000, strangerSeconds: 0.05 });
  assert.ok(budget.train.steps < 1000 && budget.train.seconds < 1);
});

test('runAll walks the plan and hands claims.mjs a record it can rule on', async () => {
  const said = [];
  const set = { name: 's', kind: 'template', source: 'go {{one:a|b}} {{int:0-9}}', examples: Array.from({ length: 12 }, (_, i) => `go ${'ab'[i % 2]} ${i % 10}`).join('\n') };
  const run = await runAll(cpuBackend, { ...FAST, presets: ['dotcube'], seeds: [101], strangers: [set], onProgress: (t) => said.push(t) });
  eq(run.v, 'gate-diffusion-run/1'); eq(run.backend, 'cpu'); eq(run.presets.length, 1); eq(run.strangers.length, 1);
  deq(said, ['dotcube · seed 101', 'stranger s']); deq(run.protocol, PROTOCOL); assert.ok(run.seconds >= 0);
  const v = verdicts(run); eq(v[0].pass, true); eq(v[3].pass, false, 'one stranger set is not three');
  const none = await runAll(cpuBackend, { ...FAST, presets: [], seeds: [1] }); deq(none.presets, []); deq(none.strangers, []);
  let trims = 0; const lost = { name: 'gpu', trim() { trims++; }, async gemm() { throw Object.assign(new Error('device lost'), { fatal: true }); } };
  const broken = await runAll(lost, { ...FAST, presets: ['service', 'dotcube'], seeds: [5], strangers: [set] });
  deq(broken.presets, [{ id: 'service', seed: 5, error: 'device lost' }, { id: 'dotcube', seed: 5, error: 'device lost' }]);
  deq(broken.strangers, [{ name: 's', error: 'device lost' }]); eq(trims, 3, 'the pool is emptied before every unit');
  eq(verdicts(broken)[0].pass, false);
  const plain = await runAll({ name: 'p', async gemm() { throw 'odd'; } }, { ...FAST, presets: ['service'], seeds: [5] }); assert.match(plain.presets[0].error, /could not run|odd/);
});

// the sealed protocol's exact output on fixed seeds (written from the sealed commit): every seed offset and every
// recorded field is pinned
const GP = {"p":{"samples":["{\"service\":\"worker\",\"env\":\"dev\",\"region\":\"ap-south\",\"replicas\":3,\"memoryMb\":3333,\"debug\":false,\"owner\":\"zfzzzuff\"}","{\"service\":\"auth\",\"env\":\"dev\",\"region\":\"us-east\",\"replicas\":3,\"memoryMb\":2333,\"port\":2233,\"debug\":true,\"owner\":\"flmzfoff\"}","{\"service\":\"web\",\"env\":\"dev\",\"region\":\"ap-south\",\"replicas\":3,\"memoryMb\":433,\"port\":3334,\"debug\":false,\"owner\":\"flkzlzk\"}"],"d":[6,6,126,31,0.25],"a":[24,0.08333333333333333],"g":[0.16666666666666666],"u":[0],"train":[2.7595,2.7431],"h":{"model":2.5109,"uniform":2.2712,"cells":99},"tg":[18,11,10,8]},"s":{"samples":["{\"a\":\"x\",\"n\":3}","{\"a\":\"x\",\"n\":2}","{\"a\":\"x\",\"n\":3}"],"train":[0.9917,1.257],"h":{"model":1.4158,"uniform":1.304,"cells":6},"novel":0}};
test('golden: a unit of the protocol is exactly reproducible', async () => {
  const near = (a, b) => assert.ok(Math.abs(a - b) <= 1e-4 * (1 + Math.abs(b)), `${a} vs ${b}`);
  const r = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202], steps: 4, timingReps: 2 });
  deq(r.samples, GP.p.samples); deq([r.diffusion.valid, r.diffusion.novel, r.diffusion.gateRemasks, r.diffusion.forced, r.diffusion.rule], GP.p.d);
  deq([r.autoregressive.forwards, r.autoregressive.rule], GP.p.a); deq([r.gateOnly.rule], GP.p.g); deq([r.networkOnly.valid], GP.p.u);
  near(r.train.first, GP.p.train[0]); near(r.train.last, GP.p.train[1]); near(r.heldOut.model, GP.p.h.model); near(r.heldOut.uniform, GP.p.h.uniform); eq(r.heldOut.cells, GP.p.h.cells);
  deq(r.trace.steps.map((t) => t.gate), GP.p.tg); assert.ok(GP.p.tg.some((x) => x > 0));
  const set = { name: 'mini', kind: 'json', source: '', examples: Array.from({ length: 20 }, (_, i) => JSON.stringify({ a: i % 3 === 0 ? 'x' : 'y', n: i % 5 })).join('\n') };
  const s = await runStranger(cpuBackend, set, 7, { ...FAST, timingReps: 2 });
  deq(s.samples, GP.s.samples); near(s.train.first, GP.s.train[0]); near(s.train.last, GP.s.train[1]); assert.ok(s.train.first > 0);
  near(s.heldOut.model, GP.s.h.model); near(s.heldOut.uniform, GP.s.h.uniform); eq(s.heldOut.cells, GP.s.h.cells); eq(s.diffusion.novel, GP.s.novel);
});
