import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PROTOCOL, runPreset, runStranger, runAll } from '../src/protocol.mjs';
import { verdicts } from '../src/claims.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';

const FAST = { trainExamples: 30, heldOutExamples: 10, mint: 3, trainStepsMax: 2, trainSeconds: 60, batch: 4, strangerHeldOut: 5, timingReps: 1 };

test('the sealed plan is fixed', () => {
  assert.deepEqual(PROTOCOL.presets, ['package', 'service', 'code', 'dotcube']); assert.deepEqual(PROTOCOL.seeds, [101, 202, 303]);
  assert.equal(PROTOCOL.steps, 8); assert.equal(PROTOCOL.mint, 32); assert.equal(PROTOCOL.strangerSeconds, 60); assert.equal(PROTOCOL.trainExamples, 500); assert.equal(PROTOCOL.heldOutExamples, 100); assert.equal(PROTOCOL.timingReps, 3); assert.equal(PROTOCOL.trainStepsMax, 400); assert.equal(PROTOCOL.temp, 0.5); assert.equal(PROTOCOL.trainSeconds, null);
  assert.ok(Object.isFrozen(PROTOCOL));
});

test('runPreset records every mode, judged independently, with a trace and (when asked) the network', async () => {
  const r = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202], keepModels: true, steps: 4, timingReps: 3 });
  assert.equal(r.id, 'service'); assert.equal(r.seed, 101); assert.equal(r.examples, 40); assert.equal(r.rejected, 0); assert.ok(r.L > 10 && r.S > 10 && r.E > r.S && r.V > 10);
  assert.equal(r.train.steps, 2); assert.ok(r.train.first > 0 && r.train.last > 0);
  assert.ok(r.heldOut.uniform > 0 && r.heldOut.model > 0 && r.heldOut.cells > 0);
  for (const k of ['diffusion', 'autoregressive']) { assert.equal(r[k].n, 9, k); assert.equal(r[k].valid, 9, k); assert.equal(r[k].runs.length, 3); assert.equal(r[k].ms, [...r[k].runs].sort((x, y) => x - y)[1], `${k} keeps the median`); }
  assert.equal(r.gateOnly.n, 3); assert.equal(r.gateOnly.valid, 3);
  assert.equal(r.diffusion.forwards, 4); assert.ok(r.autoregressive.forwards > 4); assert.ok(r.diffusion.ms >= 0 && r.autoregressive.ms >= 0);
  assert.equal(r.networkOnly.n, 3); assert.ok(r.networkOnly.valid <= 3); assert.ok(r.diffusion.novel >= 0 && r.diffusion.novel <= 9);
  assert.equal(r.dataRule, 1); assert.equal(r.samples.length, 3);
  assert.equal(r.trace.steps.length, 4); assert.equal(r.trace.tokens.length, r.V); assert.equal(r.trace.steps[3].grid.length, r.L);
  assert.ok(r.model && r.model.cfg.L === r.L);
  const second = await runPreset(cpuBackend, 'service', 202, { ...FAST, seeds: [101, 202] });
  assert.equal(second.trace, undefined); assert.equal(second.model, undefined);
  const plain = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202] }); assert.equal(plain.model, undefined); assert.ok(plain.trace);
  const bad = await runPreset(cpuBackend, 'service', 101, { ...FAST, trainExamples: 0, heldOutExamples: 0 }); assert.deepEqual(bad, { id: 'service', seed: 101, error: 'no examples to train on' });
});

test('runStranger: the stranger\'s own schema, or none, inside its training budget', async () => {
  const set = { name: 'mini', kind: 'json', source: '', examples: Array.from({ length: 20 }, (_, i) => JSON.stringify({ a: i % 3 === 0 ? 'x' : 'y', n: i % 5 })).join('\n') };
  const r = await runStranger(cpuBackend, set, 7, FAST);
  assert.equal(r.name, 'mini'); assert.equal(r.inferred, true); assert.equal(r.examples, 20); assert.equal(r.rejected, 0);
  assert.equal(r.train.steps, 2); assert.ok(r.train.seconds <= 60); assert.equal(r.diffusion.n, 3); assert.equal(r.diffusion.valid, 3);
  assert.ok(r.heldOut.uniform > 0); assert.ok(r.wallSeconds >= r.train.seconds); assert.equal(r.samples.length, 3);
  const own = await runStranger(cpuBackend, { ...set, source: '{"type":"object","properties":{"a":{"enum":["x","y"]},"n":{"type":"integer","minimum":0,"maximum":4}},"required":["a","n"]}' }, 7, FAST);
  assert.equal(own.inferred, false); assert.equal(own.diffusion.valid, 3);
  const tpl = await runStranger(cpuBackend, { name: 't', kind: 'template', source: 'SET {{ident:1-4}} = {{int:0-9}};', examples: Array.from({ length: 12 }, (_, i) => `SET v${i % 3} = ${i % 10};`).join('\n') }, 7, FAST);
  assert.equal(tpl.inferred, false); assert.equal(tpl.diffusion.valid, 3);
  const broken = await runStranger(cpuBackend, { name: 'b', kind: 'json', source: '{nope', examples: '' }, 7, FAST);
  assert.deepEqual(broken, { name: 'b', error: 'the schema is not valid JSON' });
  assert.deepEqual(await runStranger(cpuBackend, { ...set, examples: set.examples.split('\n').slice(0, 5).join('\n') }, 7, FAST), { name: 'mini', error: 'no examples to train on' });
  const budget = await runStranger(cpuBackend, set, 7, { ...FAST, trainStepsMax: 1000, strangerSeconds: 0.05 });
  assert.ok(budget.train.steps < 1000 && budget.train.seconds < 1);
});

test('runAll walks the plan and hands claims.mjs a record it can rule on', async () => {
  const said = [];
  const set = { name: 's', kind: 'template', source: 'go {{one:a|b}} {{int:0-9}}', examples: Array.from({ length: 12 }, (_, i) => `go ${'ab'[i % 2]} ${i % 10}`).join('\n') };
  const run = await runAll(cpuBackend, { ...FAST, presets: ['dotcube'], seeds: [101], strangers: [set], onProgress: (t) => said.push(t) });
  assert.equal(run.v, 'gate-diffusion-run/1'); assert.equal(run.backend, 'cpu'); assert.equal(run.presets.length, 1); assert.equal(run.strangers.length, 1);
  assert.deepEqual(said, ['dotcube · seed 101', 'stranger s']); assert.deepEqual(run.protocol, PROTOCOL); assert.ok(run.seconds >= 0);
  const v = verdicts(run); assert.equal(v[0].pass, true); assert.equal(v[3].pass, false, 'one stranger set is not three');
  const none = await runAll(cpuBackend, { ...FAST, presets: [], seeds: [1] }); assert.deepEqual(none.presets, []); assert.deepEqual(none.strangers, []);
  let trims = 0; const lost = { name: 'gpu', trim() { trims++; }, async gemm() { throw Object.assign(new Error('device lost'), { fatal: true }); } };
  const broken = await runAll(lost, { ...FAST, presets: ['service', 'dotcube'], seeds: [5], strangers: [set] });
  assert.deepEqual(broken.presets, [{ id: 'service', seed: 5, error: 'device lost' }, { id: 'dotcube', seed: 5, error: 'device lost' }]);
  assert.deepEqual(broken.strangers, [{ name: 's', error: 'device lost' }]); assert.equal(trims, 3, 'the pool is emptied before every unit');
  assert.equal(verdicts(broken)[0].pass, false);
  const plain = await runAll({ name: 'p', async gemm() { throw 'odd'; } }, { ...FAST, presets: ['service'], seeds: [5] }); assert.match(plain.presets[0].error, /could not run|odd/);
});

// the sealed protocol's exact output on fixed seeds (written from the sealed commit): every seed offset and every
// recorded field is pinned
const GP = {"p":{"samples":["{\"service\":\"worker\",\"env\":\"dev\",\"region\":\"ap-south\",\"replicas\":3,\"memoryMb\":3333,\"debug\":false,\"owner\":\"zfzzzuff\"}","{\"service\":\"auth\",\"env\":\"dev\",\"region\":\"us-east\",\"replicas\":3,\"memoryMb\":2333,\"port\":2233,\"debug\":true,\"owner\":\"flmzfoff\"}","{\"service\":\"web\",\"env\":\"dev\",\"region\":\"ap-south\",\"replicas\":3,\"memoryMb\":433,\"port\":3334,\"debug\":false,\"owner\":\"flkzlzk\"}"],"d":[6,6,126,31,0.25],"a":[24,0.08333333333333333],"g":[0.16666666666666666],"u":[0],"train":[2.7595,2.7431],"h":{"model":2.5109,"uniform":2.2712,"cells":99},"tg":[18,11,10,8]},"s":{"samples":["{\"a\":\"x\",\"n\":3}","{\"a\":\"x\",\"n\":2}","{\"a\":\"x\",\"n\":3}"],"train":[0.9917,1.257],"h":{"model":1.4158,"uniform":1.304,"cells":6},"novel":0}};
test('golden: a unit of the protocol is exactly reproducible', async () => {
  const near = (a, b) => assert.ok(Math.abs(a - b) <= 1e-4 * (1 + Math.abs(b)), `${a} vs ${b}`);
  const r = await runPreset(cpuBackend, 'service', 101, { ...FAST, seeds: [101, 202], steps: 4, timingReps: 2 });
  assert.deepEqual(r.samples, GP.p.samples); assert.deepEqual([r.diffusion.valid, r.diffusion.novel, r.diffusion.gateRemasks, r.diffusion.forced, r.diffusion.rule], GP.p.d);
  assert.deepEqual([r.autoregressive.forwards, r.autoregressive.rule], GP.p.a); assert.deepEqual([r.gateOnly.rule], GP.p.g); assert.deepEqual([r.networkOnly.valid], GP.p.u);
  near(r.train.first, GP.p.train[0]); near(r.train.last, GP.p.train[1]); near(r.heldOut.model, GP.p.h.model); near(r.heldOut.uniform, GP.p.h.uniform); assert.equal(r.heldOut.cells, GP.p.h.cells);
  assert.deepEqual(r.trace.steps.map((t) => t.gate), GP.p.tg); assert.ok(GP.p.tg.some((x) => x > 0));
  const set = { name: 'mini', kind: 'json', source: '', examples: Array.from({ length: 20 }, (_, i) => JSON.stringify({ a: i % 3 === 0 ? 'x' : 'y', n: i % 5 })).join('\n') };
  const s = await runStranger(cpuBackend, set, 7, { ...FAST, timingReps: 2 });
  assert.deepEqual(s.samples, GP.s.samples); near(s.train.first, GP.s.train[0]); near(s.train.last, GP.s.train[1]); assert.ok(s.train.first > 0);
  near(s.heldOut.model, GP.s.h.model); near(s.heldOut.uniform, GP.s.h.uniform); assert.equal(s.heldOut.cells, GP.s.h.cells); assert.equal(s.diffusion.novel, GP.s.novel);
});
