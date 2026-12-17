import { test } from 'node:test';
import assert from 'node:assert/strict';
import CLAIMS, { verdicts, receipts, summary, BARS } from '../src/claims.mjs';

const preset = (id, seed, o = {}) => ({ id, seed, L: 40,
  heldOut: { model: 1, uniform: 2, cells: 10 },
  diffusion: { ms: 100, forwards: 8, n: 32, valid: 32, novel: 31, rule: 0.9, ...o.d },
  autoregressive: { ms: 500, forwards: 40, n: 32, valid: 32, rule: 0.8, ...o.a },
  gateOnly: { n: 32, valid: 32, rule: 0.2, ...o.g }, networkOnly: { n: 32, valid: 3, ...o.u } });
const stranger = (name, o = {}) => ({ name, L: 30, train: { seconds: 60, steps: 200, ...o.t }, heldOut: { model: 1, uniform: 2, ...o.h }, diffusion: { ms: 50, n: 32, valid: 32, novel: 30, ...o.d } });
const good = () => ({ presets: [preset('a', 1), preset('a', 2), preset('b', 1)], strangers: [stranger('x'), stranger('y'), stranger('z')], backend: 'webgpu', seconds: 9 });
const pass = (run) => Object.fromEntries(verdicts(run).map((v) => [v.id, v.pass]));

test('no run: every claim pending, no receipts', () => {
  for (const r of [null, undefined, {}, { presets: [] }, 5]) { assert.deepEqual(verdicts(r).map((v) => v.pass), [null, null, null, null]); assert.deepEqual(receipts(r), []); }
  assert.deepEqual(CLAIMS.CLAIMS.map((c) => c.id), ['D1', 'D2', 'D3', 'D4']);
  assert.deepEqual(BARS, { speedup: 4, novelty: 0.9, ruleLift: 0.2, strangerSeconds: 60, strangerRatio: 0.75 });
});

test('a good run passes all four, and the numbers are pooled exactly', () => {
  const run = good(), s = summary(run);
  assert.deepEqual(pass(run), { D1: true, D2: true, D3: true, D4: true });
  assert.equal(s.minted, 3 * 96 + 96); assert.equal(s.valid, s.minted); assert.equal(s.failures, 0); assert.equal(s.speedup, 5); assert.equal(s.arMs, 1500); assert.equal(s.dMs, 300);
  assert.ok(Math.abs(s.novelty - 93 / 96) < 1e-12); assert.ok(Math.abs(s.netValidity - 9 / 96) < 1e-12); assert.equal(s.presets, 3); assert.equal(s.strangers, 3);
  assert.equal(s.byPreset.a.speedup, 5); assert.equal(s.byPreset.a.arF, 80); assert.equal(s.byPreset.a.dF, 16); assert.ok(Math.abs(s.byPreset.a.lift - 0.7) < 1e-12);
  assert.equal(s.byPreset.a.netValid, 6); assert.equal(s.byPreset.a.netN, 64); assert.equal(s.byPreset.b.novel, 31); assert.equal(s.byPreset.b.n, 32);
  const v = verdicts(run);
  assert.equal(v[0].result, '384 of 384 accepted · 0 failures'); assert.equal(v[1].result, '5.00× pooled · a 5.0× · b 5.0×');
  assert.equal(v[2].result, 'novel 96.9% · lift a +0.70 · b +0.70'); assert.equal(v[3].result, 'x 60 s, 32/32 valid, loss ×0.50 · y 60 s, 32/32 valid, loss ×0.50 · z 60 s, 32/32 valid, loss ×0.50');
  const rc = receipts(run);
  assert.deepEqual(rc.map((r) => [r.was, r.now]), [['9.4%', '100.0%'], ['1×', '5.0×'], ['0%', '96.9%'], ['60 s', '96/96']]);
  assert.match(rc[0].label, /384 gated structures/);
});

test('each bar sits exactly where CLAIMS.md puts it', () => {
  let r = good(); r.presets[0].diffusion.valid = 31; assert.equal(pass(r).D1, false); assert.match(verdicts(r)[0].result, /1 failures/);
  r = good(); r.strangers[1].diffusion.valid = 31; assert.equal(pass(r).D1, false);
  r = good(); r.presets[0].autoregressive.valid = 0; assert.equal(pass(r).D1, false);
  r = good(); r.presets[0].gateOnly.valid = 0; assert.equal(pass(r).D1, false);
  r = good(); r.presets[0].networkOnly.valid = 0; assert.equal(pass(r).D1, true, 'the network alone is a contrast, not a claim');
  r = good(); r.presets.push({ id: 'c', error: 'boom' }); assert.equal(pass(r).D1, false);
  r = good(); r.strangers[0] = { name: 'x', error: 'boom' }; assert.equal(pass(r).D1, false); assert.equal(pass(r).D4, false); assert.match(verdicts(r)[3].result, /x: boom/);
  r = good(); for (const p of r.presets) { p.autoregressive.ms = 400; } assert.equal(pass(r).D2, true); for (const p of r.presets) p.autoregressive.ms = 399; assert.equal(pass(r).D2, false);
  r = good(); for (const p of r.presets) p.diffusion.ms = 0; assert.equal(pass(r).D2, false); assert.equal(verdicts(r)[1].result, 'no timings');
  r = good(); for (const p of r.presets) p.diffusion.novel = 29; assert.equal(pass(r).D3, true); for (const p of r.presets) p.diffusion.novel = 28; assert.equal(pass(r).D3, false);
  r = good(); r.presets[2].diffusion.rule = 0.5; r.presets[2].gateOnly.rule = 0.3; assert.equal(pass(r).D3, true, 'a lift of exactly 0.20 passes'); r.presets[2].gateOnly.rule = 0.31; assert.equal(pass(r).D3, false);
  r = good(); r.presets[2].gateOnly.rule = 0.9; assert.match(verdicts(r)[2].result, /b \+0\.00/); r.presets[2].gateOnly.rule = 0.95; assert.match(verdicts(r)[2].result, /b -0\.05/);
  r = { presets: Array.from({ length: 10 }, (_, i) => preset('p' + i, 1, { d: { n: 10, novel: 9 } })), strangers: good().strangers }; assert.equal(summary(r).novelty, 0.9); assert.equal(pass(r).D3, true, 'novelty of exactly 90% passes');
  r = { presets: [{ id: 'a', error: 'x' }], strangers: good().strangers }; assert.equal(pass(r).D3, false); assert.equal(pass(r).D1, false); assert.equal(summary(r).presets, 0);
  r = good(); for (const p of r.presets) for (const k of ['diffusion', 'autoregressive', 'gateOnly']) { p[k].n = 0; p[k].valid = 0; } r.strangers = []; assert.equal(pass(r).D1, false, 'nothing minted is not a pass');
  r = good(); r.presets[0].diffusion.ms = 0; assert.equal(summary(r).byPreset.a.speedup, 1000 / 100); r.presets[1].diffusion.ms = 0; assert.equal(summary(r).byPreset.a.speedup, null);
  r = good(); r.presets[0].autoregressive.ms = NaN; assert.equal(summary(r).speedup, 1000 / 300); assert.equal(summary({ presets: [null, preset('a', 1)] }).presets, 1); assert.equal(summary({ presets: [{ id: 'z', error: 'x' }, preset('a', 1)] }).presets, 1);
  assert.equal(summary({ presets: [preset('a', 1)], strangers: [null, { name: 'e', error: 'x' }, stranger('x')] }).strangers, 1);
  r = good(); r.presets[0].diffusion.rule = null; r.presets[1].diffusion.rule = null; assert.equal(pass(r).D3, false);
  r = good(); r.presets[0].diffusion.rule = null; assert.equal(pass(r).D3, true, 'a seed with no applicable regularity is left out of the mean');
  r = good(); r.strangers[0].train.seconds = 61; assert.equal(pass(r).D4, true); r.strangers[0].train.seconds = 61.5; assert.equal(pass(r).D4, false);
  r = good(); r.strangers[0].heldOut.model = 1.5; assert.equal(pass(r).D4, true); r.strangers[0].heldOut.model = 1.51; assert.equal(pass(r).D4, false);
  r = good(); r.strangers[0].heldOut.uniform = 0; assert.equal(pass(r).D4, false);
  r = good(); r.strangers[0].diffusion = { n: 0, valid: 0 }; assert.equal(pass(r).D4, false);
  r = good(); r.strangers.pop(); assert.equal(pass(r).D4, false);
  r = good(); r.strangers = []; assert.equal(pass(r).D4, false); assert.equal(verdicts(r)[3].result, 'no stranger sets'); assert.equal(receipts(r).length, 3);
});

test('garbage inside a record never throws', () => {
  const r = good(); r.presets[0].diffusion = null; r.presets[1] = null; r.strangers[0] = 7;
  assert.doesNotThrow(() => verdicts(r)); assert.doesNotThrow(() => receipts(r)); assert.doesNotThrow(() => summary(r));
  const hostile = { presets: [{ id: 'a', get diffusion() { throw new Error('x'); } }] };
  assert.doesNotThrow(() => verdicts(hostile)); assert.ok(verdicts(hostile).every((v) => v.pass === false || v.pass === null || v.pass === true));
  assert.deepEqual(summary({}).minted, 0); assert.equal(summary({}).speedup, null); assert.equal(summary({}).novelty, null); assert.equal(summary({}).netValidity, null);
  const nanRun = good(); nanRun.presets.forEach((p) => { p.diffusion.ms = NaN; }); assert.equal(summary(nanRun).speedup, null);
  const noRule = good(); noRule.presets.forEach((p) => { p.gateOnly.rule = undefined; }); assert.equal(summary(noRule).byPreset.a.lift, null); assert.equal(pass(noRule).D3, false);
});
