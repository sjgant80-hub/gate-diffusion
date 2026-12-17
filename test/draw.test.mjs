import { test } from 'node:test';
import assert from 'node:assert/strict';
import { pcg, unif, MIN_W, packMachine, scratchLayout, drawRef } from '../src/draw.mjs';
import { lit, seq, alt, rep, oneOf, opt, compileGrammar, accepts, sample, detokenize } from '../src/grammar.mjs';
import { mulberry32 } from '../vendor/stitch/kernel.mjs';

const m = compileGrammar(seq([lit('{'), rep(seq([oneOf(['a', 'bb', 'c']), opt(oneOf(['1', '2']))]), 1, 3, ','), lit('}')])).machine;
const { L, V } = m;
const masked = (n) => Array.from({ length: n }, () => new Int32Array(L).fill(-1));

test('the random stream: PCG hash, 24-bit uniforms, the same numbers the WGSL makes', () => {
  assert.equal(pcg(0), 129708002); assert.equal(pcg(1), 2831084092); assert.equal(pcg(4294967295), 3861530882);
  assert.equal(pcg(-1), pcg(4294967295)); assert.equal(MIN_W, 1e-12);
  for (const [s, k] of [[0, 0], [1, 2], [99, 7], [4294967295, 1 << 23]]) { const u = unif(s, k); assert.ok(u >= 0 && u < 1); assert.equal(u * 16777216, Math.floor(u * 16777216)); }
  assert.equal(unif(5, 3), (pcg((5 ^ pcg(3)) >>> 0) >>> 8) / 16777216); assert.notEqual(unif(5, 3), unif(5, 4)); assert.notEqual(unif(5, 3), unif(6, 3));
  const xs = Array.from({ length: 4000 }, (_, k) => unif(17, k)), mean = xs.reduce((a, x) => a + x, 0) / xs.length;
  assert.ok(Math.abs(mean - 0.5) < 0.02, `mean ${mean}`);
});

test('the machine packs into one buffer with every table at its offset; scratch is sized per grid', () => {
  const pk = packMachine(m), o = pk.o;
  assert.deepEqual([o.S, o.L, o.V, o.Wd, o.G, o.nSets, o.start, o.Sw], [m.S, m.L, m.V, m.Wd, m.G, m.toff.length - 1, m.start, (m.S + 31) >> 5]);
  const tables = [['final', m.final], ['goff', m.goff], ['gto', m.gto], ['gset', m.gset], ['gfrom', m.gfrom], ['rgoff', m.rgoff], ['rgrp', m.rgrp], ['toff', m.toff], ['ttok', m.ttok], ['tbits', m.tbits]];
  let at = 0;
  for (const [k, a] of tables) { assert.equal(o[k], at, k); assert.deepEqual(Array.from(pk.u32.subarray(o[k], o[k] + a.length)), Array.from(a, (x) => x >>> 0), k); at += a.length; }
  assert.equal(pk.u32.length, at);
  assert.equal(packMachine(null), null); assert.equal(packMachine({ ...m, goff: [] }), null); assert.equal(packMachine({ ...m, L: 1.5 }), null);
  const s1 = scratchLayout(m, 1), s3 = scratchLayout(m, 3), nSets = m.toff.length - 1, Sw = (m.S + 31) >> 5;
  assert.deepEqual(s1.per, { w: L * V, sums: L * nSets, alpha: (L + 1) * m.S, bt: (L + 1) * Sw, abits: L * m.Wd, egrp: L, amax: L });
  assert.deepEqual(s3.f, { w: 0, sums: 3 * L * V, alpha: 3 * (L * V + L * nSets), total: 3 * (L * V + L * nSets + (L + 1) * m.S) });
  assert.deepEqual(s3.u, { bt: 0, abits: 3 * (L + 1) * Sw, egrp: 3 * ((L + 1) * Sw + L * m.Wd), amax: 3 * ((L + 1) * Sw + L * m.Wd + L), total: 3 * ((L + 1) * Sw + L * m.Wd + 2 * L) });
  assert.equal(s3.bytes, 4 * (s3.f.total + s3.u.total));
  assert.equal(scratchLayout(m, 0), null); assert.equal(scratchLayout(m, 1.5), null); assert.equal(scratchLayout(null, 2), null);
});

test('the reference draw: every grid valid, the committed cells kept, the same distribution as the gate\'s own sampler', () => {
  const rng = mulberry32(5), N = 3000, lg1 = Float32Array.from({ length: L * V }, () => (rng() - 0.5) * 4), logits = new Float32Array(N * L * V);
  for (let r = 0; r < N; r++) logits.set(lg1, r * L * V);
  const got = drawRef(m, masked(N), logits, 0.7, Array.from({ length: N }, (_, r) => Math.imul(r, 2654435761) >>> 0));
  assert.ok(got.every((x) => accepts(m, x.grid)));
  const w = new Float32Array(L * V);
  for (let i = 0; i < L; i++) { let mx = -Infinity; for (let t = 0; t < V; t++) mx = Math.max(mx, lg1[i * V + t] / 0.7); let s = 0; for (let t = 0; t < V; t++) s += Math.exp(lg1[i * V + t] / 0.7 - mx); for (let t = 0; t < V; t++) w[i * V + t] = Math.exp(lg1[i * V + t] / 0.7 - mx) / s; }
  const r2 = mulberry32(9), cpu = Array.from({ length: N }, () => sample(m, new Int32Array(L).fill(-1), w, r2).grid);
  const count = (gs) => { const c = new Map(); for (const g of gs) { const k = detokenize(m, g); c.set(k, (c.get(k) || 0) + 1); } return c; };
  const a = count(got.map((x) => x.grid)), b = count(cpu);
  // the most likely grids: their frequencies agree within sampling noise
  for (const [k, n] of [...b].sort((x, y) => y[1] - x[1]).slice(0, 6)) assert.ok(Math.abs((a.get(k) || 0) - n) < 4 * Math.sqrt(n) + 5, `${k}: ${a.get(k)} vs ${n}`);
  let tv = 0; for (const k of new Set([...a.keys(), ...b.keys()])) tv += Math.abs((a.get(k) || 0) - (b.get(k) || 0)) / N;
  assert.ok(tv / 2 < 0.15, `total variation ${tv / 2}`);
  // committed cells: kept, and one cell committed changes what the rest can be
  const c = new Int32Array(L).fill(-1); c[1] = m.tokens.indexOf('bb');
  const k = drawRef(m, [c, c], new Float32Array(2 * L * V), 1, [1, 2]);
  for (const x of k) { assert.equal(x.grid[1], c[1]); assert.ok(accepts(m, x.grid)); assert.equal(x.choices[1], 1); assert.equal(x.conf[1], 1); assert.ok(x.choices[0] === 1); }
});

test('per cell: choices, the chosen token\'s share among the allowed, and the forbidden favourite', () => {
  // all weight on one token the gate forbids at the first cell; uniform elsewhere
  const lg = new Float32Array(L * V), tA = m.tokens.indexOf('a'), tB = m.tokens.indexOf('bb'), close = m.tokens.indexOf('}');
  lg[0 * V + tA] = 9;            // cell 0 must be '{': 'a' there is forbidden
  lg[1 * V + tB] = 3;            // cell 1 may be a, bb or c: bb favoured
  const [x] = drawRef(m, [new Int32Array(L).fill(-1)], lg, 1, [7]);
  assert.equal(x.bad[0], 1); assert.equal(x.choices[0], 1); assert.equal(x.conf[0], 1); assert.equal(m.tokens[x.grid[0]], '{');
  assert.equal(x.choices[1], 3); assert.equal(x.bad[1], 0);
  const share = Math.exp(lg[1 * V + x.grid[1]]) / [tA, tB, m.tokens.indexOf('c')].reduce((s, t) => s + Math.exp(lg[1 * V + t]), 0);
  assert.ok(Math.abs(x.conf[1] - share) < 1e-6, `${x.conf[1]} vs ${share}`);
  assert.ok(x.grid.includes(close));
  // the favourite wins most of the time at cell 1
  const N = 400, many = drawRef(m, Array.from({ length: N }, () => new Int32Array(L).fill(-1)), Float32Array.from({ length: N * L * V }, (_, q) => lg[q % (L * V)]), 1, Array.from({ length: N }, (_, r) => r + 1));
  const nb = many.filter((y) => y.grid[1] === tB).length; assert.ok(nb > 0.75 * N && nb < 0.97 * N, `${nb}`);
  // temperature sharpens
  const cold = drawRef(m, Array.from({ length: N }, () => new Int32Array(L).fill(-1)), Float32Array.from({ length: N * L * V }, (_, q) => lg[q % (L * V)]), 0.3, Array.from({ length: N }, (_, r) => r + 1));
  assert.ok(cold.filter((y) => y.grid[1] === tB).length > nb);
});

test('a seed decides the draw; a dead commit gives null; malformed input gives null', () => {
  const lg = Float32Array.from({ length: 2 * L * V }, (_, q) => Math.sin(q));
  assert.deepEqual(drawRef(m, masked(2), lg, 0.5, [3, 4]), drawRef(m, masked(2), lg, 0.5, [3, 4]));
  assert.notDeepEqual(drawRef(m, masked(2), lg, 0.5, [3, 4])[0].grid, drawRef(m, masked(2), lg, 0.5, [5, 4])[0].grid);
  const dead = new Int32Array(L).fill(-1); dead[0] = m.tokens.indexOf('}');
  const r = drawRef(m, [dead, new Int32Array(L).fill(-1)], lg, 0.5, [1, 2]); assert.equal(r[0], null); assert.ok(accepts(m, r[1].grid));
  assert.equal(drawRef(null, masked(1), lg.subarray(0, L * V), 1, [1]), null);
  assert.equal(drawRef(m, masked(2), lg, 1, [1]), null, 'a seed per grid');
  assert.equal(drawRef(m, masked(2), lg.subarray(0, L * V), 1, [1, 2]), null, 'logits for every grid');
  assert.equal(drawRef(m, masked(1), lg.subarray(0, L * V), 0, [1]), null, 'temperature above 0');
  assert.equal(drawRef(m, [new Int32Array(L + 1).fill(-1)], new Float32Array((L + 1) * V), 1, [1]), null);
  const off = new Int32Array(L).fill(-1); off[2] = V; assert.equal(drawRef(m, [off], lg.subarray(0, L * V), 1, [1]), null);
  const neg = new Int32Array(L).fill(-1); neg[2] = -2; assert.equal(drawRef(m, [neg], lg.subarray(0, L * V), 1, [1]), null);
  assert.equal(drawRef(m, 'x', lg, 1, [1]), null); assert.equal(drawRef(m, [null], lg.subarray(0, L * V), 1, [1]), null);
  const frac = Array.from({ length: L }, () => -1); frac[3] = 0.5; assert.equal(drawRef(m, [frac], lg.subarray(0, L * V), 1, [1]), null);
});

// golden: the reference draw's exact output on six fixed cases (committed PAD cells, a committed middle cell, tied
// logits, a token set wider than 32, a flat network, three temperatures), recorded from the sealed src/draw.mjs. Any
// change to the algorithm's arithmetic, its order or its random stream shows here.
import { readFileSync } from 'node:fs';
import { chars } from '../src/grammar.mjs';
test('golden: the reference draw reproduces its sealed output exactly', () => {
  const G = JSON.parse(readFileSync(new URL('./draw.golden.json', import.meta.url), 'utf8'));
  const g1 = compileGrammar(seq([lit('{'), rep(seq([oneOf(['a', 'bb', 'c']), opt(oneOf(['1', '2']))]), 1, 3, ','), lit('}')])).machine;
  const g2 = compileGrammar(seq([lit('<'), chars('abcdefghijklmnopqrstuvwxyz0123456789', 1, 3), opt(seq([lit(':'), oneOf(['x', 'yy'])])), lit('>')])).machine;
  assert.ok(g2.Wd > 1, 'the wide case needs more than one bitset word');
  const scen = (name, m, N, temp, seedBase, mkCommit, mkLogit) => {
    const r = mulberry32(seedBase), commits = Array.from({ length: N }, (_, k) => mkCommit(m, k, r)), logits = Float32Array.from({ length: N * m.L * m.V }, (_, q) => mkLogit(q, r));
    const res = drawRef(m, commits, logits, temp, Array.from({ length: N }, (_, k) => seedBase * 7 + k));
    assert.deepEqual(res.map((x) => x && { grid: Array.from(x.grid), conf: Array.from(x.conf), choices: Array.from(x.choices), bad: Array.from(x.bad) }), G[name].res, name);
    for (let k = 0; k < N; k++) if (res[k]) { assert.ok(accepts(m, res[k].grid), name); commits[k].forEach((t, i) => { if (t >= 0) { assert.equal(res[k].grid[i], t); assert.equal(res[k].choices[i], 1); assert.equal(res[k].conf[i], 1); } }); }
  };
  const free = (m) => new Int32Array(m.L).fill(-1);
  scen('free', g1, 5, 0.7, 11, free, (q, r) => (r() - 0.5) * 6);
  scen('padTail', g1, 4, 1.3, 12, (m, k) => { const c = free(m); for (let i = m.L - 1 - k; i < m.L; i++) c[i] = 0; return c; }, (q, r) => (r() - 0.5) * 3);
  scen('mid', g1, 4, 1, 13, (m, k) => { const c = free(m); c[1] = m.tokens.indexOf(['a', 'bb', 'c', 'a'][k]); if (k === 3) c[m.L - 1] = 0; return c; }, (q, r) => (r() - 0.5) * 4);
  scen('ties', g1, 3, 0.5, 14, free, (q) => (q % 5 === 0 ? 1 : 0));
  scen('wide', g2, 5, 0.9, 15, (m, k) => { const c = free(m); if (k === 1) c[m.L - 1] = 0; if (k === 2) c[1] = m.tokens.indexOf('z'); return c; }, (q, r) => (r() - 0.5) * 5);
  scen('flat', g2, 3, 2, 16, free, () => 0);
});

test('golden: a grammar whose first cell has two edge groups and whose finished states can go on (PAD committed there)', () => {
  const G = JSON.parse(readFileSync(new URL('./draw.golden.json', import.meta.url), 'utf8'));
  const g3 = compileGrammar(seq([alt([seq([lit('a'), lit('x')]), seq([lit('b'), oneOf(['y', 'z'])])]), opt(oneOf(['1', '2'])), opt(lit('!'))])).machine;
  assert.equal(g3.goff[1] - g3.goff[0], 2, 'two edge groups leave the start');
  const scen = (name, N, temp, seedBase, mkCommit, mkLogit) => {
    const r = mulberry32(seedBase), commits = Array.from({ length: N }, (_, k) => mkCommit(g3, k, r)), logits = Float32Array.from({ length: N * g3.L * g3.V }, (_, q) => mkLogit(q, r));
    const res = drawRef(g3, commits, logits, temp, Array.from({ length: N }, (_, k) => seedBase * 7 + k));
    assert.deepEqual(res.map((x) => x && { grid: Array.from(x.grid), conf: Array.from(x.conf), choices: Array.from(x.choices), bad: Array.from(x.bad) }), G[name].res, name);
    res.forEach((x, k) => { assert.ok(accepts(g3, x.grid), name); commits[k].forEach((t, i) => { if (t >= 0) assert.equal(x.grid[i], t, `${name} keeps cell ${i}`); }); });
  };
  const free = (m) => new Int32Array(m.L).fill(-1);
  scen('g3free', 8, 0.8, 21, free, (q, r) => (r() - 0.5) * 4);
  scen('g3pad2', 6, 1, 22, (m) => { const c = free(m); c[2] = 0; return c; }, (q, r) => (r() - 0.5) * 4);
  scen('g3pad23', 6, 1.2, 23, (m) => { const c = free(m); c[2] = 0; c[3] = 0; return c; }, (q, r) => (r() - 0.5) * 2);
  scen('g3one', 6, 0.6, 24, (m) => { const c = free(m); c[2] = m.tokens.indexOf('1'); return c; }, (q, r) => (r() - 0.5) * 4);
  scen('g3b', 6, 1, 25, free, (q, r) => (q % 13 === 2 ? 3 : (r() - 0.5)));
});

test('golden: two cases a differential fuzzer found, against the sealed reference', () => {
  const G = JSON.parse(readFileSync(new URL('./draw.golden.json', import.meta.url), 'utf8'));
  for (const k of ['fuzz95-0', 'fuzz89-0']) {
    const c = G[k], m = compileGrammar(c.ir).machine;
    const got = drawRef(m, c.commits.map((x) => Int32Array.from(x)), Float32Array.from(c.logits), c.temp, c.seeds);
    assert.deepEqual(got.map((x) => x && { grid: Array.from(x.grid), conf: Array.from(x.conf, (v) => Math.fround(v)), choices: Array.from(x.choices), bad: Array.from(x.bad) }), c.want, k);
    got.forEach((x, r) => { if (x) { assert.ok(accepts(m, x.grid), k); c.commits[r].forEach((t, i) => { if (t >= 0) assert.equal(x.grid[i], t); }); } });
  }
});

test('the boundaries of a draw: a uniform exactly on a weight edge takes the earlier choice; a uniform of 0 takes the first live end', () => {
  assert.equal(unif(9551789, 2), 0.5); assert.equal(unif(5864145, 0x7fffff), 0);
  // two tokens of exactly equal weight and u = 0.5: the running total lands exactly on 0 after the first, which is taken
  const two = compileGrammar(oneOf(['x', 'y'])).machine;
  const [r] = drawRef(two, [new Int32Array(two.L).fill(-1)], new Float32Array(two.L * two.V), 1, [9551789]);
  assert.equal(two.tokens[r.grid[0]], 'x');
  // two finished states, one of them (after 'a') only reachable at cell 1; at the end u = 0 must take a state that is live there
  const ends = compileGrammar(alt([seq([lit('a'), opt(oneOf(['x']))]), seq([oneOf(['b']), oneOf(['c']), opt(oneOf(['y']))])])).machine;
  const finals = Array.from(ends.final).filter(Boolean).length; assert.ok(finals >= 3, `several finished states (${finals})`);
  for (let k = 0; k < 3; k++) { const [e] = drawRef(ends, [new Int32Array(ends.L).fill(-1)], Float32Array.from({ length: ends.L * ends.V }, (_, q) => (q % 3) - k), 1, [5864145]); assert.ok(accepts(ends, e.grid), detokenize(ends, e.grid)); }
});

test('the share of the chosen token is taken over this cell\'s allowed tokens only, also when V is a multiple of 32', () => {
  const vals = Array.from({ length: 30 }, (_, k) => `t${k}`), g = compileGrammar(seq([oneOf(vals), opt(oneOf(['!']))])).machine;
  assert.equal(g.V, 32); assert.equal(g.Wd, 1);
  const lg = new Float32Array(g.L * g.V); lg[1 * g.V + 0] = 1e4;   // the NEXT cell's PAD is favoured past what exp() can hold
  for (const temp of [0.5, 1]) {
    const [x] = drawRef(g, [new Int32Array(g.L).fill(-1)], lg, temp, [3]);
    const allowed = vals.map((v) => g.tokens.indexOf(v)), mx = Math.max(...allowed.map((t) => lg[t] / temp)), s = allowed.reduce((a, t) => a + Math.exp(lg[t] / temp - mx), 0);
    assert.equal(x.choices[0], 30); assert.ok(Math.abs(x.conf[0] - Math.exp(lg[x.grid[0]] / temp - mx) / s) < 1e-6, `conf ${x.conf[0]}`);
  }
});

test('malformed input with lengths that happen to agree is still refused', () => {
  const lg = new Float32Array(L * V);
  assert.equal(drawRef(m, 'x', lg, 1, [1]), null, 'commits that are not a list, one seed, logits for one grid');
  assert.equal(drawRef(null, ['x'], lg, 1, [1]), null);
  assert.equal(drawRef(m, [new Int32Array(L).fill(-1)], lg, 1, 'x'), null, 'seeds that are not a list');
});
