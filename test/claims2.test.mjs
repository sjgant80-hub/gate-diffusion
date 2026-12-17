import { test } from 'node:test';
import assert from 'node:assert/strict';
import { CLAIMS2, BARS, verdicts2, receipts2, summary2, ablation2 } from '../src/claims2.mjs';
import C2 from '../src/claims2.mjs';

const unit = (id, seed, o = {}) => ({
  id, seed, gpuDraw: true, load: { before: 12 }, heldOut: { model: 1, uniform: 2 }, heldOutRule: 0.9,
  diffusion: { ms: 100, forwards: 8, draw: 'batch', drawFallbacks: 0, n: 96, valid: 96, novel: 95, rule: 0.8 },
  diffusionCpu: { ms: 200, n: 96, valid: 96, rule: 0.8 },
  autoregressive: { ms: 600, forwards: 60, n: 96, valid: 96, rule: 0.8 },
  gateOnly: { n: 32, valid: 32, rule: 0.3 }, networkOnly: { n: 32, valid: 2 }, ...o,
});
const stranger = (name, o = {}) => ({ name, train: { seconds: 60.4 }, heldOut: { model: 0.5, uniform: 1 }, diffusion: { n: 32, valid: 32, novel: 32 }, ...o });
const IDS = ['npm', 'pyproject', 'compose', 'js'];
const good = () => ({
  protocol: { quietLoad: 35 },
  presets: IDS.flatMap((id) => [101, 202, 303].map((s) => unit(id, s))),
  tiny: IDS.map((id) => ({ id, seed: 101, tiny: true, trained: 40, heldOut: { model: 1.8, uniform: 2 }, diffusion: { n: 32, valid: 32, novel: 10, rule: 0.4 }, gateOnly: { n: 32, valid: 32, rule: 0.3 } })),
  strangers: ['healthcheck', 'build', 'functions'].map((n) => stranger(n)),
  frozen: [{ id: 'package', seed: 101, diffusion: { ms: 50, n: 96, valid: 96, novel: 96, rule: 0.9 }, autoregressive: { ms: 200, n: 96, valid: 96 }, gateOnly: { n: 32, valid: 32, rule: 0.2 } }],
});
const pass = (run) => verdicts2(run).map((v) => v.pass);

test('a good record passes all four; nothing recorded is pending', () => {
  assert.deepEqual(pass(good()), [true, true, true, true]);
  assert.deepEqual(pass(null), [null, null, null, null]); assert.deepEqual(pass({ presets: [] }), [null, null, null, null]);
  assert.deepEqual(CLAIMS2.map((c) => c.id), ['D1', 'D2', 'D3', 'D4']); assert.equal(BARS.speedup, 4); assert.equal(BARS.novelty, 0.9); assert.equal(BARS.ruleLift, 0.2);
  const v = verdicts2(good());
  assert.equal(v[0].result, `${12 * (96 * 3 + 32) + 4 * 64 + 3 * 32 + (96 * 2 + 32)} of ${12 * (96 * 3 + 32) + 4 * 64 + 3 * 32 + (96 * 2 + 32)} accepted · 0 failures`);
  assert.match(v[1].result, /^6\.00× pooled \(GPU draw\) · npm 6\.0× · pyproject 6\.0× · compose 6\.0× · js 6\.0× · CPU draw 3\.00× · GPU draw on every unit · load ≤ 12%$/);
  assert.equal(v[2].result, 'novel 99.0% · lift npm +0.50 · pyproject +0.50 · compose +0.50 · js +0.50');
  assert.equal(v[3].result, 'healthcheck 60.4 s, 32/32 valid, loss ×0.50 · build 60.4 s, 32/32 valid, loss ×0.50 · functions 60.4 s, 32/32 valid, loss ×0.50');
  assert.equal(C2.CLAIMS2, CLAIMS2); assert.equal(C2.verdicts2, verdicts2);
});

test('D1: one failure anywhere, or one unit in error, fails it', () => {
  for (const hit of [(r) => { r.presets[4].diffusionCpu.valid = 95; }, (r) => { r.presets[0].autoregressive.valid = 95; }, (r) => { r.presets[0].gateOnly.valid = 31; }, (r) => { r.tiny[2].diffusion.valid = 31; }, (r) => { r.tiny[2].gateOnly.valid = 31; },
    (r) => { r.frozen[0].autoregressive.valid = 95; }, (r) => { r.frozen[0].gateOnly.valid = 31; }, (r) => { r.frozen[0].diffusion.valid = 95; }, (r) => { r.strangers[1].diffusion.valid = 31; }, (r) => { r.presets[3].diffusion.valid = 95; }]) {
    const r = good(); hit(r); assert.equal(pass(r)[0], false);
  }
  for (const k of ['presets', 'tiny', 'strangers', 'frozen']) { const r = good(); r[k].push({ id: 'x', error: 'boom' }); assert.equal(pass(r)[0], false, k); assert.match(verdicts2(r)[0].result, /1 units in error/); }
  const none = good(); none.presets = [{ id: 'npm', error: 'x' }]; none.tiny = []; none.strangers = []; none.frozen = []; assert.equal(pass(none)[0], false);
});

test('D2: the bar, the GPU draw on every unit, and a quiet machine', () => {
  const slow = good(); for (const p of slow.presets) p.autoregressive.ms = 399; assert.equal(pass(slow)[1], false);
  const edge = good(); for (const p of edge.presets) p.autoregressive.ms = 400; assert.equal(pass(edge)[1], true, 'exactly 4× passes');
  const cpu = good(); cpu.presets[5].diffusion.draw = 'cpu'; assert.equal(pass(cpu)[1], false); assert.match(verdicts2(cpu)[1].result, /GPU draw MISSING/);
  const nogpu = good(); nogpu.presets[0].gpuDraw = false; assert.equal(pass(nogpu)[1], false);
  const loud = good(); loud.presets[2].load.before = 36; assert.equal(pass(loud)[1], false); assert.match(verdicts2(loud)[1].result, /load ≤ 36% \(NOT quiet\)/);
  const edgeLoad = good(); edgeLoad.presets[2].load.before = 35; assert.equal(pass(edgeLoad)[1], true);
  const unmeasured = good(); delete unmeasured.presets[2].load; assert.equal(pass(unmeasured)[1], false, 'a unit with no load reading is not shown quiet');
  const noTime = good(); for (const p of noTime.presets) { p.diffusion.ms = 0; } assert.equal(pass(noTime)[1], false); assert.equal(verdicts2(noTime)[1].result, 'no timings');
  const noLimit = good(); delete noLimit.protocol; assert.equal(pass(noLimit)[1], false);
});

test('D3: novelty pooled, and the lift on every real preset', () => {
  const copy = good(); for (const p of copy.presets) p.diffusion.novel = 86; assert.equal(pass(copy)[2], false);
  const edge = good(); for (const p of edge.presets) { p.diffusion.n = 100; p.diffusion.novel = 90; } assert.equal(pass(edge)[2], true, '90% exactly');
  const low = good(); for (const p of low.presets.filter((x) => x.id === 'js')) p.diffusion.rule = 0.49; assert.equal(pass(low)[2], false); assert.match(verdicts2(low)[2].result, /js \+0\.19/);
  const edgeLift = good(); for (const p of edgeLift.presets.filter((x) => x.id === 'js')) { p.diffusion.rule = 0.75; p.gateOnly.rule = 0.5; } assert.equal(pass(edgeLift)[2], true, '+0.25');
  const three = good(); three.presets = three.presets.filter((p) => p.id !== 'js'); assert.equal(pass(three)[2], false, 'all four presets');
  const nul = good(); for (const p of nul.presets.filter((x) => x.id === 'npm')) p.diffusion.rule = null; assert.equal(pass(nul)[2], false); assert.match(verdicts2(nul)[2].result, /npm \?/);
  const neg = good(); for (const p of neg.presets.filter((x) => x.id === 'npm')) p.gateOnly.rule = 0.9; assert.match(verdicts2(neg)[2].result, /npm -0\.10/);
  const mean = good(); mean.presets[0].diffusion.rule = 0.2; assert.equal(summary2(mean).byPreset.npm.ruleModel, (0.2 + 0.8 + 0.8) / 3);
});

test('D4: the three round-2 stranger sets', () => {
  for (const hit of [(s) => { s[0].train.seconds = 61.01; }, (s) => { s[1].diffusion.valid = 31; }, (s) => { s[2].heldOut.model = 0.76; }, (s) => { s[0].diffusion.n = 0; s[0].diffusion.valid = 0; }, (s) => { s.pop(); }, (s) => { s[1] = { name: 'build', error: 'x' }; }]) {
    const r = good(); hit(r.strangers); assert.equal(pass(r)[3], false);
  }
  const edge = good(); edge.strangers[0].train.seconds = 61; edge.strangers[1].heldOut.model = 0.75; assert.equal(pass(edge)[3], true);
  const err = good(); err.strangers[1] = { name: 'build', error: 'boom' }; assert.match(verdicts2(err)[3].result, /build: boom/);
  const none = good(); none.strangers = []; assert.equal(verdicts2(none)[3].result, 'no stranger sets');
});

test('summary, ablation rows and receipts are worked out from the record', () => {
  const s = summary2(good());
  assert.equal(s.presets, 12); assert.equal(s.strangers, 3); assert.equal(s.errors, 0); assert.equal(s.speedup, 6); assert.equal(s.speedupCpu, 3); assert.equal(s.maxLoad, 12); assert.equal(s.quiet, true); assert.equal(s.gpuDraw, true); assert.equal(s.fallbacks, 0);
  assert.equal(s.netValidity, 2 / 32); assert.equal(s.novelty, 95 / 96); assert.equal(s.byPreset.js.heldRatio, 0.5); assert.equal(s.byPreset.js.ruleData, 0.9); assert.equal(s.byPreset.js.seeds, 3);
  assert.equal(s.frozen.package.speedup, 4); assert.ok(Math.abs(s.frozen.package.lift - 0.7) < 1e-12); assert.equal(s.frozen.package.speedupCpu, null);
  const a = ablation2(good());
  const corpus = a.filter((x) => x.piece === 'corpus'), draw = a.filter((x) => x.piece === 'draw'), frozen = a.filter((x) => x.piece === 'frozen');
  assert.equal(corpus.length, 4); assert.equal(draw.length, 4); assert.equal(frozen.length, 1);
  assert.deepEqual(corpus[0], { piece: 'corpus', preset: 'npm', real: { lift: (0 + 0.8 + 0.8 + 0.8) / 3 - (0 + 0.3 + 0.3 + 0.3) / 3, novelty: 95 / 96, heldRatio: 0.5, trained: null }, tiny: { lift: 0.4 - 0.3, novelty: 10 / 32, heldRatio: 0.9, trained: 40 } });
  assert.deepEqual(draw[0], { piece: 'draw', preset: 'npm', gpu: 6, cpu: 3, dMs: 100, cMs: 200, arMs: 600, dF: 8, arF: 60 });
  assert.deepEqual(frozen[0].preset, 'package');
  assert.deepEqual(ablation2(null), []);
  const tl = good(); tl.tiny[0].diffusion.rule = null; assert.equal(ablation2(tl)[0].tiny.lift, null);
  const tz = good(); tz.tiny[0].diffusion.n = 0; tz.tiny[0].heldOut.uniform = 0; assert.equal(ablation2(tz)[0].tiny.novelty, null); assert.equal(ablation2(tz)[0].tiny.heldRatio, null);
  const r = receipts2(good());
  assert.deepEqual(r.map((x) => [x.was, x.now]), [['6.3%', '100.0%'], ['3.0×', '6.0×'], ['+0.00', '+0.50'], ['0%', '99.0%']]);
  assert.deepEqual(receipts2(null), []);
  const nc = good(); for (const p of nc.presets) p.diffusionCpu.ms = 0; assert.equal(receipts2(nc)[1].was, '1×');
});

test('a record that cannot be read is failed, never passed', () => {
  const bad = { presets: [{ get id() { throw new Error('x'); } }] };
  assert.ok(verdicts2(bad).every((v) => v.pass === false || v.pass === null));
  const weird = { presets: [7, null, 'x'], strangers: 'no', tiny: {}, frozen: null };
  assert.ok(verdicts2(weird).every((v) => v.pass !== true));
});

test('the edges: the bar exactly, nothing timed, nothing minted, an empty or broken record, a NaN', () => {
  // the lift exactly at the bar passes (one seed a preset)
  const one = good(); one.presets = IDS.map((id) => unit(id, 101, { diffusion: { ...unit(id, 101).diffusion, rule: 0.25 }, gateOnly: { n: 32, valid: 32, rule: 0.05 } }));
  assert.equal(summary2(one).byPreset.npm.lift, 0.2); assert.equal(pass(one)[2], true);
  // a preset with no diffusion timing shows ? (never Infinity), and its CPU-draw factor is null
  const zero = good(); for (const p of zero.presets.filter((x) => x.id === 'npm')) { p.diffusion.ms = 0; p.diffusionCpu.ms = 0; }
  assert.match(verdicts2(zero)[1].result, / npm \?× /); assert.equal(summary2(zero).byPreset.npm.speedup, null); assert.equal(summary2(zero).byPreset.npm.speedupCpu, null);
  assert.equal(ablation2(zero).find((x) => x.piece === 'draw' && x.preset === 'npm').cpu, null);
  const flat = good(); for (const p of flat.presets) { p.diffusion.ms = 0; p.diffusionCpu.ms = 0; }
  assert.equal(summary2(flat).speedup, null); assert.equal(summary2(flat).speedupCpu, null);
  // nothing minted is not a pass, even with no failures
  const empty = good(); empty.presets = [unit('npm', 101, { diffusion: { ms: 1, n: 0, valid: 0, novel: 0 }, diffusionCpu: { ms: 1, n: 0, valid: 0 }, autoregressive: { ms: 1, n: 0, valid: 0 }, gateOnly: { n: 0, valid: 0 } })]; empty.tiny = []; empty.strangers = []; empty.frozen = [];
  assert.equal(summary2(empty).minted, 0); assert.equal(pass(empty)[0], false);
  // a record whose every real unit errored: no GPU draw shown, no quiet machine shown
  const errs = good(); errs.presets = [{ id: 'npm', error: 'x' }];
  assert.equal(summary2(errs).gpuDraw, false); assert.equal(summary2(errs).quiet, false); assert.equal(summary2(errs).maxLoad, null);
  // a NaN regularity rate is left out of the mean, not carried into it
  const nan = good(); nan.presets.find((x) => x.id === 'npm').diffusion.rule = NaN;
  assert.ok(Math.abs(summary2(nan).byPreset.npm.ruleModel - 0.8) < 1e-12); assert.match(verdicts2(nan)[2].result, /npm \+0\.50/);
  const inf = good(); for (const p of inf.presets.filter((x) => x.id === 'npm')) p.diffusion.rule = Infinity; assert.equal(summary2(inf).byPreset.npm.ruleModel, null); assert.match(verdicts2(inf)[2].result, /npm \?/);
  // the network-alone counts per preset
  const s = summary2(good()); assert.equal(s.byPreset.npm.netValid, 6); assert.equal(s.byPreset.npm.netN, 96); assert.equal(s.byPreset.npm.n, 288); assert.equal(s.byPreset.npm.novel, 285);
  const miss = good(); for (const p of miss.presets) delete p.networkOnly; assert.equal(summary2(miss).byPreset.npm.netValid, 0); assert.equal(summary2(miss).byPreset.npm.netN, 0); assert.equal(summary2(miss).netValidity, null);
});

test('a lift of exactly zero is written +0.00', () => {
  const r = good(); for (const p of r.presets.filter((x) => x.id === 'js')) p.diffusion.rule = 0.3;
  assert.match(verdicts2(r)[2].result, /js \+0\.00$/);
});
