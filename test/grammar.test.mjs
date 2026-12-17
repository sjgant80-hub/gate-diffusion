import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as G from '../src/grammar.mjs';
import { mulberry32 } from '../vendor/stitch/kernel.mjs';

const { lit, seq, alt, opt, rep, chars, oneOf, int, words, obj } = G;
const M = (ir) => { const r = G.compileGrammar(ir); assert.ok(r.machine, r.error); return r.machine; };
// every valid grid, by walking the automaton's edges directly (no lattice code)
function grids(m) {
  const out = [], path = [];
  const go = (s, i) => {
    if (i === m.L) { if (m.final[s]) out.push(Int32Array.from(path)); return; }
    for (let e = m.off[s]; e < m.off[s + 1]; e++) { path.push(m.etok[e]); go(m.eto[e], i + 1); path.pop(); }
  };
  go(m.start, 0);
  return out;
}
// the language of an IR, enumerated straight from the IR (independent of the compiler)
function lang(n) {
  switch (n.t) {
    case 'lit': return [n.s];
    case 'seq': return n.items.reduce((acc, x) => { const r = lang(x), o = []; for (const a of acc) for (const b of r) o.push(a + b); return o; }, ['']);
    case 'alt': return n.items.flatMap(lang);
    case 'opt': return ['', ...lang(n.item)];
    case 'oneOf': return n.values.slice();
    case 'words': return n.list.slice();
    case 'int': { const o = []; for (let k = Math.ceil(n.min); k <= Math.floor(n.max); k++) o.push(String(k)); return o; }
    case 'chars': {
      const set = Array.from(n.set), first = n.first == null ? set : Array.from(n.first), o = [];
      const go = (s) => { if (s.length >= n.min && !(n.exclude || []).includes(s)) o.push(s); if (s.length === n.max) return; for (const c of s.length ? set : first) go(s + c); };
      go(''); return o;
    }
    case 'rep': { const one = lang(n.item), o = []; const go = (s, k) => { if (k >= n.min) o.push(s); if (k === n.max) return; for (const x of one) go(k ? s + n.sep + x : x, k + 1); }; go('', 0); return o; }
    case 'obj': {
      const o = [];
      const go = (i, s, first) => { if (i === n.props.length) { o.push(n.open + s + n.close); return; } const p = n.props[i]; for (const v of lang(p.value)) go(i + 1, s + (first ? '' : n.sep) + p.key + v, false); if (!p.required) go(i + 1, s, first); };
      go(0, '', true); return o;
    }
    default: throw new Error('?');
  }
}
const text = (m, g) => G.detokenize(m, g);
const same = (a, b) => assert.deepEqual([...new Set(a)].sort(), [...new Set(b)].sort());

const CASES = {
  obj: obj([{ key: '"a":', value: oneOf(['1', '2']), required: true }, { key: '"b":', value: chars('xy', 1, 2), required: false }, { key: '"c":', value: seq([lit('['), rep(oneOf(['t', 'f']), 0, 2, ','), lit(']')]), required: false }]),
  optional: obj([{ key: 'p', value: lit('1'), required: false }, { key: 'q', value: lit('2'), required: false }, { key: 'r', value: lit('3'), required: false }], '<', '>', ';'),
  ints: alt([int(-12, 7), seq([lit('x'), int(95, 103)])]),
  negOnly: int(-21, -9),
  zeroStart: int(0, 12),
  words: words(['1.5', '1.25', '2', '12.5', '0.5']),
  ident: chars('abcdo', 1, 3, ['do', 'abc', 'a'], 'ad'),
  identNoEx: chars('ab', 0, 2),
  rep: seq([lit('('), rep(seq([lit('k'), opt(lit('!'))]), 1, 3, ' '), lit(')')]),
  alts: alt([lit('aa'), seq([lit('a'), lit('a')]), lit('b')]),
};

test('the compiled automaton accepts exactly the language of its grammar', () => {
  for (const [name, ir] of Object.entries(CASES)) { const m = M(ir); same(grids(m).map((g) => text(m, g)), lang(ir)); assert.ok(m.L >= 1, name); }
});

test('L is the longest whole in tokens, and shorter wholes are padded with token 0', () => {
  const m = M(seq([lit('a'), opt(lit('b')), rep(lit('c'), 0, 2)]));
  assert.equal(m.L, 4); assert.equal(m.tokens[0], '');
  const gs = grids(m), lens = gs.map((g) => g.filter((t) => t !== 0).length);
  assert.equal(Math.max(...lens), 4); assert.equal(Math.min(...lens), 1);
  for (const g of gs) { const k = g.indexOf(0); if (k >= 0) assert.ok(g.slice(k).every((t) => t === 0)); }
});

test('neighbouring literals are glued into one token', () => {
  const m = M(seq([lit('{'), seq([lit('"a'), lit('":')]), lit(''), oneOf(['1', '2']), lit('}')]));
  assert.ok(m.tokens.includes('{"a":')); assert.equal(m.L, 3);
});

test('allowed() is exactly the brute-force set of tokens that can still complete', () => {
  let rs = 12345; const rnd = () => { rs = (rs * 1103515245 + 12345) >>> 0; return rs / 4294967296; };
  for (const ir of [CASES.obj, CASES.ints, CASES.ident, CASES.rep, CASES.optional]) {
    const m = M(ir), all = grids(m);
    for (let trial = 0; trial < 25; trial++) {
      const base = all[Math.floor(rnd() * all.length)], c = Int32Array.from(base);
      for (let i = 0; i < m.L; i++) if (rnd() < 0.6) c[i] = -1;
      if (trial % 5 === 4) c[Math.floor(rnd() * m.L)] = Math.floor(rnd() * m.V);
      const fit = all.filter((g) => g.every((t, i) => c[i] < 0 || c[i] === t));
      const A = G.allowed(m, c);
      assert.equal(G.alive(m, c), fit.length > 0);
      for (let i = 0; i < m.L; i++) for (let t = 0; t < m.V; t++) assert.equal(A[i * m.V + t], fit.some((g) => g[i] === t) ? 1 : 0, `cell ${i} token ${t}`);
    }
  }
});

test('viterbi returns the best valid grid under the scores, agreeing with the commitments', () => {
  let rs = 99; const rnd = () => { rs = (rs * 1103515245 + 12345) >>> 0; return rs / 4294967296; };
  for (const ir of [CASES.obj, CASES.ints, CASES.rep]) {
    const m = M(ir), all = grids(m);
    for (let trial = 0; trial < 12; trial++) {
      const lp = new Float32Array(m.L * m.V).map(() => -5 * rnd());
      const c = new Int32Array(m.L).fill(-1);
      if (trial % 3 === 1) { const g = all[Math.floor(rnd() * all.length)], i = Math.floor(rnd() * m.L); c[i] = g[i]; }
      const score = (g) => g.reduce((a, t, i) => a + lp[i * m.V + t], 0);
      const fit = all.filter((g) => g.every((t, i) => c[i] < 0 || c[i] === t)), best = Math.max(...fit.map(score));
      const v = G.viterbi(m, c, lp);
      assert.ok(v && G.accepts(m, v)); assert.ok(Math.abs(score(v) - best) < 1e-4);
      for (let i = 0; i < m.L; i++) if (c[i] >= 0) assert.equal(v[i], c[i]);
    }
    const dead = new Int32Array(m.L).fill(-1); dead[0] = m.V - 1; dead[1] = m.V - 1; dead[m.L - 1] = m.V - 1;
    if (!G.alive(m, dead)) assert.equal(G.viterbi(m, dead, new Float32Array(m.L * m.V)), null);
  }
  const m = M(oneOf(['a', 'b'])), lp = new Float32Array(m.L * m.V).fill(0);
  lp[m.tokens.indexOf('b')] = 1; assert.equal(G.detokenize(m, G.viterbi(m, new Int32Array(1).fill(-1), lp)), 'b');
  lp[m.tokens.indexOf('a')] = NaN; lp[m.tokens.indexOf('b')] = -3; assert.equal(G.detokenize(m, G.viterbi(m, new Int32Array(1).fill(-1), lp)), 'b');
});

test('accepts, firstBad, tokenize and detokenize agree', () => {
  const m = M(CASES.obj);
  for (const s of lang(CASES.obj)) { const g = G.tokenize(m, s); assert.ok(g, s); assert.equal(G.detokenize(m, g), s); assert.equal(G.accepts(m, g), true); assert.equal(G.firstBad(m, g), -1); }
  for (const s of ['{"a":3}', '{"b":x}', '{"a":1,"b":}', '{"a":1', '', '{"a":1,"c":[t,]}']) assert.equal(G.tokenize(m, s), null, s);
  const g = G.tokenize(m, '{"a":1,"b":xy}'), bad = Int32Array.from(g);
  bad[1] = g[0]; assert.equal(G.firstBad(m, bad), 1); assert.equal(G.accepts(m, bad), false);
  const short = Int32Array.from(g); short.fill(0, 1); assert.equal(G.firstBad(m, short), 1);
  const s2 = M(seq([lit('a'), lit('b'), oneOf(['c', 'd'])])), t2 = G.tokenize(s2, 'abd');
  assert.equal(G.firstBad(s2, Int32Array.from([t2[0], t2[0]])), 1); assert.equal(G.firstBad(s2, Int32Array.from([t2[1], 0])), 0);
  assert.equal(G.accepts(m, [...g].map((t) => (t === 0 ? -1 : t))), false);
  assert.equal(G.tokenize(M(rep(lit('ab'), 0, 3)), 'ababababab'.slice(0, 8)), null);
});

test('integers: bounds exact, no leading zeros, negatives, ranges across lengths', () => {
  same(lang(CASES.negOnly), grids(M(CASES.negOnly)).map((g) => text(M(CASES.negOnly), g)));
  const z = M(CASES.zeroStart), zs = grids(z).map((g) => text(z, g));
  assert.ok(zs.includes('0') && zs.includes('12') && !zs.includes('01') && !zs.includes('13') && !zs.includes('-0'));
  assert.equal(zs.length, 13);
  const one = M(int(7, 7)); assert.deepEqual(grids(one).map((g) => text(one, g)), ['7']);
  const wide = M(int(9, 1000)), ws = new Set(grids(wide).map((g) => text(wide, g)));
  assert.equal(ws.size, 992); assert.ok(ws.has('9') && ws.has('10') && ws.has('999') && ws.has('1000') && !ws.has('8') && !ws.has('1001'));
  assert.ok(G.compileGrammar(int(5, 4)).error); assert.ok(G.compileGrammar(int(0.5, 0.7)).error);
  assert.ok(G.compileGrammar(int(-Infinity, 3)).error);
});

test('words share their suffixes: thousands of numbers cost few states', () => {
  const list = []; for (let k = 0; k <= 9999; k++) list.push(String(k / 100));
  const m = M(words(list));
  assert.ok(m.S < 60, `S = ${m.S}`);
  assert.ok(G.tokenize(m, '99.99') && G.tokenize(m, '0.5') && !G.tokenize(m, '0.50') && !G.tokenize(m, '100'));
  assert.ok(G.compileGrammar(words([])).error);
  assert.ok(G.compileGrammar(words(Array.from({ length: 20001 }, (_, i) => String(i)))).error);
});

test('the limits are enforced with a reason', () => {
  assert.match(G.compileGrammar(rep(chars('ab', 1, 1), 0, 300)).error, /repeat/);
  assert.match(G.compileGrammar(rep(oneOf(['a', 'b']), 3, 2)).error, /repeat/);
  assert.match(G.compileGrammar(chars('', 1, 2)).error, /character/);
  assert.match(G.compileGrammar(chars('ab', 3, 2)).error, /character/);
  assert.match(G.compileGrammar(chars('ab', 1, 65)).error, /character/);
  assert.match(G.compileGrammar(chars('ab', 1, 2, [], '')).error, /character/);
  assert.match(G.compileGrammar(alt([])).error, /empty/);
  assert.match(G.compileGrammar(oneOf([])).error, /empty/);
  assert.match(G.compileGrammar(lit('')).error, /empty whole/);
  assert.match(G.compileGrammar({ t: 'nope' }).error, /unknown/);
  assert.match(G.compileGrammar(rep(rep(oneOf(['a', 'b']), 64, 64), 5, 5)).error, /limit|too large/);
  assert.match(G.compileGrammar(rep(rep(chars('ab', 0, 30), 64, 64), 64, 64)).error, /too many states/);
  const wide = Array.from({ length: 3000 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join('');
  assert.match(G.compileGrammar(chars(wide, 1, 60)).error, /too many edges/);
  assert.ok(G.compileGrammar(chars(wide, 1, 40)).machine);
  assert.ok(G.compileGrammar(chars(wide, 1, 49)).machine, '49 × 3000 = 147,000 edges is inside the limit');
  assert.match(G.compileGrammar(chars(wide, 1, 51)).error, /too many edges/);
  assert.ok(G.compileGrammar(rep(lit('a'), 0, 0)).error);
  const big = G.compileGrammar(seq([rep(lit('a'), 64, 64), rep(lit('b'), 64, 64), rep(lit('c'), 64, 64), rep(lit('d'), 64, 64)])); assert.equal(big.machine.L, 256);
  assert.match(G.compileGrammar(seq([rep(lit('a'), 64, 64), rep(lit('b'), 64, 64), rep(lit('c'), 64, 64), rep(lit('d'), 64, 64), lit('e')])).error, /257 tokens; the limit is 256/);
  assert.equal(G.LIMITS.L, 256);
});

test('an excluded word is refused while its prefixes and extensions are kept', () => {
  const m = M(CASES.ident), all = new Set(grids(m).map((g) => text(m, g)));
  assert.ok(!all.has('do') && !all.has('abc') && !all.has('a'));
  assert.ok(all.has('d') && all.has('dob') && all.has('ab') && all.has('ac') && !all.has('b') && !all.has('o'));
  same([...all], lang(CASES.ident));
  const zero = M(chars('a', 0, 1, [''])); assert.deepEqual(grids(zero).map((g) => text(zero, g)).sort(), ['', 'a']);
});

test('left to right: nextAllowed and advance follow the all-masked backward table', () => {
  for (const ir of [CASES.obj, CASES.rep, CASES.ident]) {
    const m = M(ir), Bt = G.backTable(m), all = grids(m);
    for (const g of all.slice(0, 40)) {
      let st = [m.start];
      for (let i = 0; i < m.L; i++) {
        const A = G.nextAllowed(m, Bt, st, i), pre = all.filter((h) => h.slice(0, i).every((t, k) => t === g[k]));
        for (let t = 0; t < m.V; t++) assert.equal(A[t], pre.some((h) => h[i] === t) ? 1 : 0);
        st = G.advance(m, Bt, st, i, g[i]); assert.ok(st.length > 0);
      }
      assert.ok(st.some((s) => m.final[s] === 1));
    }
    assert.deepEqual(G.advance(m, Bt, [m.start], 0, m.V + 5), []);
  }
});

test('garbage at the edge returns null or false, never a throw', () => {
  const m = M(CASES.obj), g = new Int32Array(m.L).fill(-1);
  for (const bad of [null, undefined, 5, 'x', {}, { off: 1 }]) {
    assert.equal(G.alive(bad, g), false); assert.equal(G.allowed(bad, g), null); assert.equal(G.viterbi(bad, g, new Float32Array(1)), null);
    assert.equal(G.accepts(bad, g), false); assert.equal(G.firstBad(bad, g), 0); assert.equal(G.tokenize(bad, 'x'), null); assert.equal(G.detokenize(bad, g), null);
    assert.equal(G.backTable(bad), null); assert.equal(G.nextAllowed(bad, null, [0], 0), null); assert.equal(G.advance(bad, null, [0], 0, 1), null);
  }
  assert.equal(G.alive(m, [1, 2]), false); assert.equal(G.allowed(m, new Int32Array(m.L).fill(m.V)), null); assert.equal(G.allowed(m, new Int32Array(m.L).fill(-2)), null);
  assert.equal(G.allowed(m, Array.from({ length: m.L }, () => 0.5)), null);
  assert.equal(G.viterbi(m, g, new Float32Array(3)), null); assert.equal(G.viterbi(m, g, null), null);
  assert.equal(G.accepts(m, new Int32Array(m.L - 1)), false); assert.equal(G.tokenize(m, 7), null); assert.equal(G.detokenize(m, [1]), null);
  const Bt = G.backTable(m);
  assert.equal(G.nextAllowed(m, Bt, [m.S], 0), null); assert.equal(G.nextAllowed(m, Bt, [-1], 0), null); assert.equal(G.nextAllowed(m, Bt, 'x', 0), null);
  assert.equal(G.nextAllowed(m, Bt, [0], m.L), null); assert.equal(G.nextAllowed(m, Bt, [0], -1), null); assert.equal(G.nextAllowed(m, new Uint8Array(3), [0], 0), null);
  assert.equal(G.advance(m, Bt, [0], 0, 0.5), null); assert.equal(G.advance(m, Bt, [0], m.L, 1), null); assert.equal(G.advance(m, Bt, [0], -1, 1), null);
  assert.ok(G.nextAllowed(m, Bt, [0], m.L - 1)); assert.ok(G.advance(m, Bt, [0], m.L - 1, 0));
  const noOwner = { ...m, owner: null }; assert.equal(G.alive(noOwner, g), false);
  const zeroL = { ...m, L: 0 }; assert.equal(G.alive(zeroL, []), false);
  const badS = { ...m, S: m.S + 1 }; assert.equal(G.alive(badS, g), false);
  assert.ok(G.compileGrammar({ t: 'seq', items: [null] }).error);
});

test('sample draws whole valid grids: uniform under equal weights, weighted otherwise, agreeing with commitments', () => {
  const rnd = mulberry32(7);
  const m = M(CASES.obj), all = grids(m), ones = new Float32Array(m.L * m.V).fill(1);
  const u = M(CASES.optional), uAll = grids(u), count = new Map(), uOnes = new Float32Array(u.L * u.V).fill(1);
  for (let k = 0; k < 120 * uAll.length; k++) { const r = G.sample(u, new Int32Array(u.L).fill(-1), uOnes, rnd); assert.ok(G.accepts(u, r.grid)); const t = text(u, r.grid); count.set(t, (count.get(t) || 0) + 1); }
  assert.equal(count.size, uAll.length);
  let chi = 0; for (const c of count.values()) chi += (c - 120) ** 2 / 120;
  assert.ok(chi < 20, `chi-square ${chi.toFixed(1)} over ${uAll.length} grids`);
  const c = new Int32Array(m.L).fill(-1), g0 = all[3]; c[0] = g0[0]; c[2] = g0[2];
  const fit = all.filter((g) => g[0] === c[0] && g[2] === c[2]);
  for (let k = 0; k < 40; k++) { const r = G.sample(m, c, ones, rnd); assert.equal(r.grid[0], c[0]); assert.equal(r.grid[2], c[2]); assert.ok(fit.some((g) => g.every((t, i) => t === r.grid[i]))); assert.deepEqual(r.A, G.allowed(m, c)); }
  const w = new Float32Array(m.L * m.V).fill(1), b = m.tokens.indexOf('2'); w[2 * m.V + b] = 50;
  let hits = 0; for (let k = 0; k < 200; k++) if (G.sample(m, new Int32Array(m.L).fill(-1), w, rnd).grid[2] === b) hits++;
  assert.ok(hits > 180, `${hits} of 200 take the heavy token`);
  const z = new Float32Array(m.L * m.V); z[2 * m.V + b] = 1;
  for (let k = 0; k < 20; k++) assert.ok(G.accepts(m, G.sample(m, new Int32Array(m.L).fill(-1), z, rnd).grid), 'zero weights fall back to a floor');
  const nanW = new Float32Array(m.L * m.V).fill(NaN); assert.ok(G.accepts(m, G.sample(m, new Int32Array(m.L).fill(-1), nanW, rnd).grid));
  const dead = new Int32Array(m.L).fill(-1); dead[0] = m.V - 1; dead[1] = m.V - 1;
  assert.equal(G.sample(m, dead, ones, rnd), null);
  const full = Int32Array.from(all[0]); assert.deepEqual(G.sample(m, full, ones, rnd).grid, full);
  assert.equal(G.sample(null, c, ones, rnd), null); assert.equal(G.sample(m, c, new Float32Array(3), rnd), null); assert.equal(G.sample(m, c, ones, 5), null); assert.equal(G.sample(m, [1], ones, rnd), null);
  const big = M(CASES.ident), bAll = grids(big), bc = new Map();
  for (let k = 0; k < 20 * bAll.length; k++) { const t = text(big, G.sample(big, new Int32Array(big.L).fill(-1), new Float32Array(big.L * big.V).fill(1), rnd).grid); bc.set(t, (bc.get(t) || 0) + 1); }
  assert.equal(bc.size, bAll.length); let chi2 = 0; for (const x of bc.values()) chi2 += (x - 20) ** 2 / 20; assert.ok(chi2 < bAll.length * 1.6, `chi-square ${chi2.toFixed(1)}`);
});

test('the machine groups edges by state pair, and its token sets are exact', () => {
  const m = M(CASES.ident);
  assert.equal(m.goff[m.S], m.G); assert.ok(m.G < m.E);
  for (let s = 0; s < m.S; s++) {
    const want = new Map(); for (let e = m.off[s]; e < m.off[s + 1]; e++) { if (!want.has(m.eto[e])) want.set(m.eto[e], []); want.get(m.eto[e]).push(m.etok[e]); }
    const got = new Map(); for (let g = m.goff[s]; g < m.goff[s + 1]; g++) { assert.equal(m.gfrom[g], s); const k = m.gset[g]; got.set(m.gto[g], Array.from(m.ttok.slice(m.toff[k], m.toff[k + 1]))); for (let t = 0; t < m.V; t++) assert.equal((m.tbits[k * m.Wd + (t >> 5)] >>> (t & 31)) & 1, got.get(m.gto[g]).includes(t) ? 1 : 0); }
    assert.deepEqual([...got.keys()].sort(), [...want.keys()].sort());
    for (const [v, t] of want) assert.deepEqual([...got.get(v)].sort((a, b) => a - b), [...t].sort((a, b) => a - b));
  }
  for (let s = 0; s < m.S; s++) for (let k = m.rgoff[s]; k < m.rgoff[s + 1]; k++) assert.equal(m.gto[m.rgrp[k]], s);
  for (let s = 0; s < m.S; s++) for (let k = m.roff[s]; k < m.roff[s + 1]; k++) assert.equal(m.eto[m.redge[k]], s);
  assert.equal(m.rgoff[m.S], m.G); assert.equal(m.roff[m.S], m.E);
  const wide = M(oneOf(Array.from({ length: 70 }, (_, i) => 't' + i))); assert.equal(wide.Wd, 3); assert.equal(wide.G, 3);
  const d = M(alt([seq([lit('a'), lit('b')]), seq([lit('a'), lit('c')])]));
  for (let s = 0; s < d.S; s++) { const seen = new Set(); for (let e = d.off[s]; e < d.off[s + 1]; e++) { assert.ok(!seen.has(d.etok[e]), 'deterministic: one edge per token'); seen.add(d.etok[e]); } }
});

test('edges the mutation gate asked about: first letters, short exclusions, integer edges, exact limits', () => {
  const lg = (ir) => { const m = M(ir); same(grids(m).map((g) => text(m, g)), lang(ir)); return m; };
  lg(chars('abc', 1, 2, [], 'a')); lg(chars('abc', 2, 2)); lg(chars('ab', 2, 3, ['ab'])); lg(chars('abc', 2, 3, ['ab', 'bca'], 'ab'));
  lg(int(-3, 0)); lg(int(37, 452)); lg(int(-452, -37)); lg(int(105, 1210));
  assert.ok(G.compileGrammar(chars('ab', 1, 64)).machine, 'a 64-letter string is inside the limit');
  assert.match(G.compileGrammar(int(0, 1e20)).error, /bad number range/); assert.match(G.compileGrammar(int(-1e20, 0)).error, /bad number range/);
  assert.ok(G.compileGrammar(words(Array.from({ length: 20000 }, (_, i) => String(i)))).machine, 'exactly 20,000 words is inside the limit');
  // exactly the state limit: an alternative of N two-token sequences builds N + 2 states before determinising
  const two = (n) => alt(Array.from({ length: n }, () => seq([oneOf(['a']), oneOf(['b'])])));
  assert.ok(G.compileGrammar(two(59998)).machine, '60,000 states is inside the limit');
  assert.match(G.compileGrammar(two(59999)).error, /too many states/);
  // exactly the edge limit: n first tokens, then up to 49 of 3,000 letters, plus 50 PAD edges = 150,000
  const wide = Array.from({ length: 3000 }, (_, i) => String.fromCodePoint(0x4e00 + i)).join('');
  const many = (n) => seq([oneOf(Array.from({ length: n }, (_, i) => 'q' + i)), chars(wide, 1, 49)]);
  const exact = G.compileGrammar(many(2950)); assert.ok(exact.machine, exact.error); assert.equal(exact.machine.E, 150000);
  assert.match(G.compileGrammar(many(2951)).error, /too many edges/);
});

test('randomised against brute force: alive, allowed, sample, left to right and firstBad on partial, broken and dead grids', () => {
  const rnd = mulberry32(2024);
  const SET = [CASES.obj, CASES.ints, CASES.ident, CASES.rep, CASES.optional, CASES.words, CASES.alts, alt([seq([oneOf(['a', 'b']), opt(lit('c')), oneOf(['d', 'e'])]), seq([lit('a'), rep(oneOf(['x', 'y']), 1, 3, '.')])])];
  for (const ir of SET) {
    const m = M(ir), all = grids(m), Bt = G.backTable(m);
    for (let trial = 0; trial < 60; trial++) {
      const base = all[Math.floor(rnd() * all.length)], c = Int32Array.from(base);
      for (let i = 0; i < m.L; i++) if (rnd() < 0.55) c[i] = -1;
      if (trial % 3 === 0) c[Math.floor(rnd() * m.L)] = Math.floor(rnd() * m.V);
      const fit = all.filter((g) => g.every((t, i) => c[i] < 0 || c[i] === t)), A = G.allowed(m, c), sm = G.sample(m, c, new Float32Array(m.L * m.V).fill(1), rnd);
      assert.equal(G.alive(m, c), fit.length > 0);
      for (let i = 0; i < m.L; i++) for (let t = 0; t < m.V; t++) assert.equal(A[i * m.V + t], fit.some((g) => g[i] === t) ? 1 : 0);
      if (!fit.length) assert.equal(sm, null);
      else { assert.ok(G.accepts(m, sm.grid)); for (let i = 0; i < m.L; i++) if (c[i] >= 0) assert.equal(sm.grid[i], c[i]); assert.deepEqual(sm.A, A); }
      // a prefix of random tokens, walked left to right
      const pre = Array.from({ length: m.L }, (_, i) => (rnd() < 0.8 ? base[i] : Math.floor(rnd() * m.V)));
      const bad = all.some((g) => g.every((t, i) => t === pre[i])) ? -1 : (() => { for (let k = 0; k < m.L; k++) if (!all.some((g) => g.slice(0, k + 1).every((t, i) => t === pre[i]))) return k; return m.L; })();
      assert.equal(G.firstBad(m, Int32Array.from(pre)), bad);
      let st = [m.start];
      for (let i = 0; i < m.L && st.length; i++) {
        const NA = G.nextAllowed(m, Bt, st, i), ok = all.filter((g) => g.slice(0, i).every((t, k) => t === pre[k]));
        for (let t = 0; t < m.V; t++) assert.equal(NA[t], ok.some((g) => g[i] === t) ? 1 : 0, `left to right cell ${i} token ${t}`);
        st = G.advance(m, Bt, st, i, pre[i]);
      }
    }
  }
});

const GOLD_DRAWS = ["{\"a\":2,\"b\":x,\"c\":[f,t]}","{\"a\":2,\"c\":[t,t]}","{\"a\":1,\"c\":[f,t]}","{\"a\":1,\"b\":x,\"c\":[f,t]}","{\"a\":1,\"b\":y,\"c\":[f,t]}","{\"a\":2,\"b\":yx,\"c\":[f]}"];
test('golden: a seeded draw is exactly reproducible; a committed PAD is kept where other tokens could go', () => {
  const m = M(CASES.obj), w = new Float32Array(m.L * m.V).map((_, q) => 0.2 + ((q * 7919) % 13) / 13), rnd = mulberry32(77);
  const draws = Array.from({ length: 6 }, () => text(m, G.sample(m, new Int32Array(m.L).fill(-1), w, rnd).grid));
  assert.deepEqual(draws, GOLD_DRAWS);
  const c = new Int32Array(m.L).fill(-1); c[5] = 0;
  for (let k = 0; k < 60; k++) { const g = G.sample(m, c, w, rnd).grid; assert.ok(G.accepts(m, g)); assert.equal(g[5], 0); }
  assert.ok(G.allowed(m, new Int32Array(m.L).fill(-1))[5 * m.V] === 1 && grids(m).some((g) => g[5] !== 0), 'cell 5 can hold PAD or a token');
  assert.equal(G.compileGrammar(alt([])).error, 'empty choice'); assert.equal(G.compileGrammar(rep(lit('a'), 3, 2)).error, 'bad repeat bounds');
  assert.equal(G.allowed({ ...m, L: 0 }, []), null); assert.equal(G.sample({ ...m, L: 0 }, [], new Float32Array(0), rnd), null);
});

test('two states that share a next state but not its token: no token, and no draw, crosses over', () => {
  // after "a" only y may follow; after "b" only x (or, in the second grammar, x or y); both lead to the same state
  for (const second of [['x'], ['x', 'y']]) {
    const m = M(alt([seq([lit('a'), oneOf(['y']), lit('!')]), seq([lit('b'), oneOf(second), lit('!')])])), a = m.tokens.indexOf('a'), b = m.tokens.indexOf('b'), x = m.tokens.indexOf('x'), y = m.tokens.indexOf('y');
    const ca = new Int32Array(m.L).fill(-1); ca[0] = a;
    const A = G.allowed(m, ca); assert.equal(A[1 * m.V + y], 1); assert.equal(A[1 * m.V + x], 0, 'x never follows a');
    const cy = new Int32Array(m.L).fill(-1); cy[1] = y;
    const cx = new Int32Array(m.L).fill(-1); cx[1] = x;
    const rnd = mulberry32(5), w = new Float32Array(m.L * m.V).fill(1);
    for (let k = 0; k < 80; k++) {
      const g1 = G.sample(m, cy, w, rnd).grid; assert.ok(G.accepts(m, g1), text(m, g1)); assert.equal(g1[1], y);
      const g2 = G.sample(m, cx, w, rnd).grid; assert.ok(G.accepts(m, g2), text(m, g2)); assert.equal(g2[0], b, 'x only follows b');
      const g3 = G.sample(m, ca, w, rnd).grid; assert.ok(G.accepts(m, g3)); assert.equal(g3[1], y);
    }
  }
});


const GOLD_ORDER = {"ident":["aoc","aob","aca","ao","aoa","adb","aab","dac"],"identV":"adc","ints":["4","-1","-5","-9","3","-11","x99","-9"],"intsV":"4"};
test('golden: draws and the single best grid on grammars whose edges order differently by token and by target', () => {
  for (const [k, ir] of [['ident', CASES.ident], ['ints', CASES.ints]]) {
    const m = M(ir), w = new Float32Array(m.L * m.V).map((_, q) => 0.3 + ((q * 104729) % 17) / 17), r = mulberry32(11);
    assert.deepEqual(Array.from({ length: 8 }, () => text(m, G.sample(m, new Int32Array(m.L).fill(-1), w, r).grid)), GOLD_ORDER[k]);
    const lp = new Float32Array(m.L * m.V).map((_, q) => -((q * 7) % 5));
    assert.equal(text(m, G.viterbi(m, new Int32Array(m.L).fill(-1), lp)), GOLD_ORDER[k + 'V']);
  }
});

test('a state with the committed token to one place and another token to a shared place: the draw never mixes them', () => {
  // 'a d' and 'b c' converge on one state (the inner choice ends where Y starts); 'a c' goes elsewhere
  const o = (x) => oneOf([x]), m = M(alt([seq([alt([seq([o('a'), o('d')]), seq([o('b'), o('c')])]), o('Y')]), seq([o('a'), o('c'), o('Z')])]));
  const c = new Int32Array(m.L).fill(-1); c[1] = m.tokens.indexOf('c');
  const rnd = mulberry32(9), w = new Float32Array(m.L * m.V).fill(1), seen = new Set();
  for (let k = 0; k < 120; k++) { const g = G.sample(m, c, w, rnd).grid; assert.ok(G.accepts(m, g), text(m, g)); seen.add(text(m, g)); }
  assert.deepEqual([...seen].sort(), ['acZ', 'bcY']);
});
