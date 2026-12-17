import { test } from 'node:test';
import assert from 'node:assert/strict';
import { isDeepStrictEqual } from 'node:util';
// comparisons that never build a printed diff: a mutant that returns a whole network or record instead of null fails
// here at once, instead of asking the assertion library to diff megabytes of it
const eq = (a, b, m) => assert.ok(Object.is(a, b), m || `got ${typeof a === 'object' && a ? 'an object' : String(a).slice(0, 80)}, expected ${String(b).slice(0, 80)}`);
const deq = (a, b, m) => assert.ok(isDeepStrictEqual(a, b), m || 'not deep-equal');
import { makeDenoiser, denoiserForward, denoiserBackward, denoiserParams, saveDenoiser, loadDenoiser, DEFAULT_SIZE } from '../src/denoiser.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';

const CFG = { V: 5, L: 4, d: 3, H: 4, D: 4, win: 1, A: 3, seed: 3 };
const relu = (x) => (x > 0 ? x : 0);
// an independent forward, written straight from the formula in the file's header
function reference(net, ids, B) {
  const { L, d, D, V, win, H } = net.cfg, out = new Float64Array(B * L * V);
  for (let b = 0; b < B; b++) {
    const x = []; for (let i = 0; i < L; i++) x.push(Array.from({ length: d }, (_, j) => net.E.E[ids[b * L + i] * d + j] + net.P[i * d + j]));
    const flat = x.flat(), g = Array.from({ length: H }, (_, h) => relu(net.W1.b[h] + flat.reduce((a, v, k) => a + v * net.W1.W[k * H + h], 0)));
    const G = Array.from({ length: D }, (_, o) => net.Wg.b[o] + g.reduce((a, v, h) => a + v * net.Wg.W[h * D + o], 0));
    const A = net.cfg.A, lin = (lay, v, n) => Array.from({ length: n }, (_, o) => lay.b[o] + v.reduce((a, z, q) => a + z * lay.W[q * n + o], 0));
    const us = [];
    for (let i = 0; i < L; i++) {
      const win2 = []; for (let w = -win; w <= win; w++) { const k = i + w; for (let j = 0; j < d; j++) win2.push(k >= 0 && k < L ? x[k][j] : 0); }
      us.push(Array.from({ length: D }, (_, o) => relu(net.Wl.b[o] + G[o] + win2.reduce((a, v, q) => a + v * net.Wl.W[q * D + o], 0))));
    }
    const qkv = us.map((u) => lin(net.Wqkv, u, 3 * A)), qs = qkv.map((r) => r.slice(0, A)), ks = qkv.map((r) => r.slice(A, 2 * A)), vs = qkv.map((r) => r.slice(2 * A));
    for (let i = 0; i < L; i++) {
      const sc = ks.map((k) => qs[i].reduce((a, z, q) => a + z * k[q], 0) / Math.sqrt(A)), mx = Math.max(...sc), ex = sc.map((z) => Math.exp(z - mx)), tot = ex.reduce((a, z) => a + z, 0);
      const att = Array.from({ length: A }, (_, q) => ex.reduce((a, e, j) => a + (e / tot) * vs[j][q], 0)), ao = lin(net.Wa, att, D), u = us[i];
      const h = u.map((v, o) => v + relu(net.W2.b[o] + u.reduce((a, w2, q) => a + w2 * net.W2.W[q * D + o], 0)) + ao[o]);
      for (let t = 0; t < V; t++) out[(b * L + i) * V + t] = net.Wo.b[t] + h.reduce((a, v, q) => a + v * net.Wo.W[q * V + t], 0);
    }
  }
  return out;
}
const ids = Int32Array.from([0, 5, 2, 4, 1, 1, 5, 3]);   // 5 = MASK

test('the forward pass is the formula: every cell\'s logits match an independent loop', async () => {
  const net = makeDenoiser(CFG);
  for (let q = 0; q < net.W1.b.length; q++) net.W1.b[q] = 0.1 * (q % 3) - 0.05;
  for (const k of ['Wg', 'Wl', 'W2', 'Wo', 'Wqkv', 'Wa']) for (let q = 0; q < net[k].b.length; q++) net[k].b[q] = 0.03 * ((q % 5) - 2);
  const out = await denoiserForward(cpuBackend, net, ids, 2), ref = reference(net, ids, 2);
  eq(out.logits.length, 2 * 4 * 5); eq(out.V, 5);
  for (let q = 0; q < ref.length; q++) assert.ok(Math.abs(out.logits[q] - ref[q]) < 1e-4, `logit ${q}: ${out.logits[q]} vs ${ref[q]}`);
  const wide = makeDenoiser({ ...CFG, win: 2 }), o2 = await denoiserForward(cpuBackend, wide, ids, 2), r2 = reference(wide, ids, 2);
  for (let q = 0; q < r2.length; q++) assert.ok(Math.abs(o2.logits[q] - r2[q]) < 1e-4);
  const none = makeDenoiser({ ...CFG, win: 0 }), o3 = await denoiserForward(cpuBackend, none, ids, 2), r3 = reference(none, ids, 2);
  for (let q = 0; q < r3.length; q++) assert.ok(Math.abs(o3.logits[q] - r3[q]) < 1e-4);
});

test('the hand-written backward pass matches finite differences on every parameter group', async () => {
  const net = makeDenoiser({ ...CFG, seed: 11 }), B = 2;
  for (const k of ['W1', 'Wg', 'Wl', 'W2', 'Wo', 'Wqkv', 'Wa']) for (let q = 0; q < net[k].b.length; q++) net[k].b[q] = 0.05 * ((q % 3) - 1) + 0.02;
  const coef = Float64Array.from({ length: B * CFG.L * CFG.V }, (_, q) => Math.sin(q * 1.7));
  const lossOf = async () => { const o = await denoiserForward(cpuBackend, net, ids, B); let s = 0; for (let q = 0; q < coef.length; q++) s += coef[q] * o.logits[q]; return s; };
  const ps = denoiserParams(net); for (const p of ps) p.g.fill(0);
  const o = await denoiserForward(cpuBackend, net, ids, B);
  eq(await denoiserBackward(cpuBackend, net, o.cache, Float32Array.from(coef)), true);
  let checked = 0;
  for (const p of ps) {
    const stride = Math.max(1, Math.floor(p.w.length / 9));
    for (let q = 0; q < p.w.length; q += stride) {
      const keep = p.w[q], h = 1e-3;
      p.w[q] = keep + h; const up = await lossOf(); p.w[q] = keep - h; const dn = await lossOf(); p.w[q] = keep;
      const num = (up - dn) / (2 * h);
      assert.ok(Math.abs(num - p.g[q]) < 2e-2 * (1 + Math.abs(num)), `grad ${q}: numeric ${num} vs backprop ${p.g[q]}`);
      checked++;
    }
  }
  assert.ok(checked > 110);
  eq(ps.length, 16); eq(ps.filter((p) => p.decay).length, 7);
  const bigger = net.E.gE.reduce((a, x) => a + Math.abs(x), 0); assert.ok(bigger > 0, 'embeddings receive gradient');
  assert.ok(net.gP.some((x) => x !== 0), 'positions receive gradient');
});

test('sizes, initialisation and the save / load round trip', async () => {
  const net = makeDenoiser({ V: 7, L: 6, seed: 2 });
  deq({ d: net.cfg.d, H: net.cfg.H, D: net.cfg.D, win: net.cfg.win, A: net.cfg.A }, { ...DEFAULT_SIZE }); eq(net.Wqkv.W.length, 128 * 96); eq(net.Wa.W.length, 32 * 128);
  const wa = net.Wa.W.reduce((a, x) => a + x * x, 0) / net.Wa.W.length; assert.ok(wa > 0.012 && wa < 0.02, `Wa variance ${wa} is half-scaled He`);
  eq(net.E.E.length, 8 * 24); eq(net.P.length, 6 * 24); eq(net.W1.W.length, 6 * 24 * 192); eq(net.Wl.W.length, 5 * 24 * 128); eq(net.Wo.W.length, 128 * 7);
  assert.ok(net.P.every((x) => Math.abs(x) <= 0.1)); assert.ok(net.P.some((x) => x !== 0));
  const fresh = makeDenoiser({ V: 7, L: 6, seed: 2 }); deq(fresh.Wo.W, net.Wo.W);
  const twin = makeDenoiser({ V: 7, L: 6, seed: 9 }); ((a, b) => assert.ok(!isDeepStrictEqual(a, b), "deep-equal"))(twin.Wo.W, net.Wo.W);
  deq(makeDenoiser({ V: 7, L: 6, seed: 0 }).Wo.W, makeDenoiser({ V: 7, L: 6, seed: 1 }).Wo.W);
  const wo = makeDenoiser({ V: 7, L: 6, seed: 2, d: 24 }); const s = wo.Wo.W.reduce((a, x) => a + x * x, 0) / wo.Wo.W.length;
  assert.ok(s > 0.003 && s < 0.006, `Wo variance ${s} is half-scaled He`);
  const saved = saveDenoiser(net), back = loadDenoiser(JSON.parse(JSON.stringify({ cfg: saved.cfg, tensors: Object.fromEntries(Object.entries(saved.tensors).map(([k, v]) => [k, Array.from(v)])) })) );
  eq(Object.keys(saved.tensors).length, 16);
  const x = Int32Array.from([1, 2, 7, 0, 3, 3]);
  deq((await denoiserForward(cpuBackend, back, x, 1)).logits, (await denoiserForward(cpuBackend, net, x, 1)).logits);
  const short = { cfg: saved.cfg, tensors: { ...saved.tensors, WoW: new Float32Array(3) } }; eq(loadDenoiser(short), null);
  eq(loadDenoiser({ cfg: saved.cfg, tensors: { ...saved.tensors, E: undefined } }), null);
  eq(loadDenoiser(null), null); eq(loadDenoiser({ cfg: saved.cfg }), null); eq(loadDenoiser({ cfg: { V: 0, L: 2 }, tensors: {} }), null);
});

test('malformed input at the edge returns null; a fatal backend error still propagates', async () => {
  const net = makeDenoiser(CFG);
  for (const c of [null, {}, { V: 0, L: 3 }, { V: 3, L: 0 }, { V: 4097, L: 3 }, { V: 3, L: 4097 }, { V: 2.5, L: 3 }, { V: 3, L: 3, d: 0 }, { V: 3, L: 3, H: 1025 }, { V: 3, L: 3, win: -1 }, { V: 3, L: 3, D: 1.5 }, { V: 3, L: 3, A: 0 }, { V: 3, L: 3, A: 1025 }]) eq(makeDenoiser(c), null, JSON.stringify(c));
  assert.ok(makeDenoiser({ V: 4096, L: 1, d: 1, H: 1, D: 1, win: 0 })); assert.ok(makeDenoiser({ V: 1, L: 2, d: 1024, H: 1, D: 1, win: 1024 }));
  eq(denoiserParams(null), null); eq(denoiserParams({ cfg: CFG }), null); eq(saveDenoiser({}), null);
  eq(await denoiserForward(cpuBackend, net, ids, 3), null); eq(await denoiserForward(cpuBackend, net, ids, 0), null); eq(await denoiserForward(cpuBackend, net, ids, 1.5), null);
  eq(await denoiserForward(null, net, ids, 2), null); eq(await denoiserForward({}, net, ids, 2), null); eq(await denoiserForward(cpuBackend, null, ids, 2), null);
  eq(await denoiserForward(cpuBackend, net, null, 2), null);
  eq(await denoiserForward(cpuBackend, net, Int32Array.from([0, 6, 0, 0]), 1), null); eq(await denoiserForward(cpuBackend, net, [0, -1, 0, 0], 1), null);
  eq(await denoiserForward(cpuBackend, net, [0, 0.5, 0, 0], 1), null);
  assert.ok(await denoiserForward(cpuBackend, net, [0, 5, 0, 0], 1));
  const o = await denoiserForward(cpuBackend, net, ids, 2);
  eq(await denoiserBackward(cpuBackend, net, o.cache, new Float32Array(3)), null); eq(await denoiserBackward(cpuBackend, null, o.cache, new Float32Array(40)), null);
  eq(await denoiserBackward(cpuBackend, net, null, new Float32Array(40)), null); eq(await denoiserBackward(cpuBackend, net, o.cache, null), null);
  const broken = { name: 'x', async gemm() { throw new Error('plain'); } };
  eq(await denoiserForward(broken, net, ids, 2), null); eq(await denoiserBackward(broken, net, o.cache, new Float32Array(40)), null);
  const lost = { name: 'gpu', async gemm() { throw Object.assign(new Error('device lost'), { fatal: true }); } };
  await assert.rejects(denoiserForward(lost, net, ids, 2), /device lost/); await assert.rejects(denoiserBackward(lost, net, o.cache, new Float32Array(40)), /device lost/);
});

test('attention, made loud: three grids, every cell, still exactly the formula (forward and backward)', async () => {
  const net = makeDenoiser({ ...CFG, seed: 21 }), ids3 = Int32Array.from([0, 5, 2, 4, 1, 1, 5, 3, 2, 2, 0, 5]);
  for (const k of ['W1', 'Wg', 'Wl', 'W2', 'Wo', 'Wqkv', 'Wa']) for (let q = 0; q < net[k].b.length; q++) net[k].b[q] = 0.04 * ((q % 3) - 1) + 0.03;   // off every ReLU kink
  for (let q = 0; q < net.Wqkv.W.length; q++) net.Wqkv.W[q] *= 3;
  for (let q = 0; q < net.Wa.W.length; q++) net.Wa.W[q] *= 6;
  const out = await denoiserForward(cpuBackend, net, ids3, 3), ref = reference(net, ids3, 3);
  let spread = 0; for (let q = 0; q < ref.length; q++) { assert.ok(Math.abs(out.logits[q] - ref[q]) < 1e-3 * (1 + Math.abs(ref[q])), `logit ${q}: ${out.logits[q]} vs ${ref[q]}`); spread = Math.max(spread, Math.abs(ref[q])); }
  assert.ok(spread > 1, 'the attention is loud enough to matter');
  const coef = Float64Array.from({ length: 3 * CFG.L * CFG.V }, (_, q) => Math.cos(q * 0.9));
  const lossOf = async () => { const o = await denoiserForward(cpuBackend, net, ids3, 3); let s = 0; for (let q = 0; q < coef.length; q++) s += coef[q] * o.logits[q]; return s; };
  const ps = denoiserParams(net); for (const p of ps) p.g.fill(0);
  const o = await denoiserForward(cpuBackend, net, ids3, 3); await denoiserBackward(cpuBackend, net, o.cache, Float32Array.from(coef));
  for (const p of ps) for (let q = 0; q < p.w.length; q += Math.max(1, Math.floor(p.w.length / 7))) {
    const keep = p.w[q], h = 2e-3; p.w[q] = keep + h; const up = await lossOf(); p.w[q] = keep - h; const dn = await lossOf(); p.w[q] = keep;
    const num = (up - dn) / (2 * h); assert.ok(Math.abs(num - p.g[q]) < 5e-2 * (1 + Math.abs(num)), `grad ${q}: ${num} vs ${p.g[q]}`);
  }
});
