// grammar.mjs — THE GATE. A schema (JSON Schema, a code template, a Konomi dot-cube vocabulary) is first written as a small
// grammar (the IR below), then compiled into a token automaton over a fixed-length grid of L cells. The gate then answers,
// exactly and deterministically, the three questions parallel diffusion needs:
//   allowed(commit)        for every still-masked cell, which tokens can sit there so that SOME valid whole still exists
//   alive(commit)          do the cells committed so far still leave at least one valid whole
//   viterbi(commit, logp)  the single highest-scoring valid whole that agrees with every committed cell
// Every answer is a forward-backward pass over the lattice (cell position × automaton state). So a structure this gate lets
// through is valid by construction — there is no sampling of a broken output and no repair afterwards.
// Pure and total: no DOM, no I/O, and garbage at the exported edge returns null (or false) instead of throwing.

// ---- the IR ------------------------------------------------------------------------------------------------------------
// lit(s) one fixed token · seq([..]) one after another · alt([..]) one of · opt(x) x or nothing · rep(x, min, max, sep)
// x repeated min..max times with sep between · chars(set, min, max, exclude) a free string from a character set, not one of
// the excluded words · oneOf(values) one token from a list · int(min, max) a whole number in range, digit by digit ·
// words(list) one of a finite list of strings, letter by letter (numbers with decimals use this)
export const lit = (s) => ({ t: 'lit', s: String(s) });
export const seq = (items) => ({ t: 'seq', items });
export const alt = (items) => ({ t: 'alt', items });
export const opt = (item) => ({ t: 'opt', item });
export const rep = (item, min, max, sep = '') => ({ t: 'rep', item, min, max, sep });
export const chars = (set, min, max, exclude = [], first = null) => ({ t: 'chars', set, min, max, exclude, first });
export const oneOf = (values) => ({ t: 'oneOf', values: values.map(String) });
export const int = (min, max) => ({ t: 'int', min, max });
export const words = (list) => ({ t: 'words', list: list.map(String) });
// obj(props, open, close, sep): props in a fixed order, each { key, value, required }; key is the literal written before the
// value (for JSON '"name":'). Optional members never leave a stray separator: the compiler tracks "written one yet?".
export const obj = (props, open = '{', close = '}', sep = ',') => ({ t: 'obj', props, open, close, sep });

export const LIMITS = Object.freeze({ states: 60000, edges: 150000, L: 256, words: 20000, chars: 64, rep: 64 });

// flatten nested seqs and glue neighbouring literals into one token: fewer cells, the same language
function norm(n) {
  if (n.t !== 'seq') return n;
  const out = [];
  const push = (x) => {
    if (x.t === 'seq') { for (const y of x.items) push(norm(y)); return; }
    if (x.t === 'lit' && x.s === '') return;
    if (x.t === 'lit' && out.length && out[out.length - 1].t === 'lit') { out[out.length - 1] = lit(out[out.length - 1].s + x.s); return; }
    out.push(x);
  };
  for (const x of n.items) push(x);
  return out.length === 1 ? out[0] : { t: 'seq', items: out };
}

// ---- compile: IR → epsilon-free automaton ------------------------------------------------------------------------------
function builder() {
  const tokIndex = new Map([['', 0]]), tokens = [''];   // token 0 is PAD (written as nothing)
  const eps = [], tok = [];                             // eps[s] = [to…]; tok[s] = [[t, to]…]
  let nS = 0;
  const g = {
    tokens, tokIndex,
    state() { if (nS >= LIMITS.states) throw new Error('grammar too large: too many states'); eps.push([]); tok.push([]); return nS++; },
    eps(a, b) { eps[a].push(b); },
    tok(a, s, b) { let t = tokIndex.get(s); if (t === undefined) { t = tokens.length; tokens.push(s); tokIndex.set(s, t); } tok[a].push([t, b]); },
    get n() { return nS; }, epsA: eps, tokA: tok,
  };
  return g;
}

function compileInto(g, node, from, to) {
  const n = norm(node);
  switch (n && n.t) {
    case 'lit': if (n.s === '') g.eps(from, to); else g.tok(from, n.s, to); return;
    case 'seq': {
      let cur = from;
      n.items.forEach((x, i) => { const nx = i === n.items.length - 1 ? to : g.state(); compileInto(g, x, cur, nx); cur = nx; });
      if (!n.items.length) g.eps(from, to);
      return;
    }
    case 'alt': if (!n.items.length) throw new Error('empty choice'); for (const x of n.items) compileInto(g, x, from, to); return;
    case 'opt': compileInto(g, n.item, from, to); g.eps(from, to); return;
    case 'oneOf': if (!n.values.length) throw new Error('empty list of values'); for (const v of n.values) { if (v === '') g.eps(from, to); else g.tok(from, v, to); } return;
    case 'rep': {
      const min = n.min | 0, max = n.max | 0;
      if (min < 0 || max < min || max > LIMITS.rep) throw new Error('bad repeat bounds');
      if (max === 0) { g.eps(from, to); return; }
      let cur = from;
      if (min === 0) g.eps(from, to);
      for (let k = 1; k <= max; k++) {
        const nx = g.state();
        compileInto(g, k === 1 ? n.item : seq([lit(n.sep), n.item]), cur, nx);
        if (k >= min) g.eps(nx, to);
        cur = nx;
      }
      return;
    }
    case 'chars': {
      const set = [...new Set(Array.from(String(n.set)))], min = n.min | 0, max = n.max | 0;
      const first = n.first == null ? set : [...new Set(Array.from(String(n.first)))];
      if (!set.length || !first.length || min < 0 || max < min || max > LIMITS.chars) throw new Error('bad character string');
      const okWord = (w) => Array.from(w).every((c, i) => (i ? set : first).includes(c));
      const ex = (n.exclude || []).map(String).filter((w) => w.length >= Math.max(1, min) && w.length <= max && okWord(w));
      if (!ex.length) {
        let cur = from;
        if (min === 0) g.eps(from, to);
        for (let k = 1; k <= max; k++) { const nx = g.state(); for (const c of k === 1 ? first : set) g.tok(cur, c, nx); if (k >= min) g.eps(nx, to); cur = nx; }
        return;
      }
      // excluded words: walk a trie of them alongside; leaving the trie drops into a plain counting chain
      const trie = [{ kids: new Map(), end: false, depth: 0 }];
      for (const w of ex) { let t = 0; for (const c of w) { let k = trie[t].kids.get(c); if (k === undefined) { k = trie.length; trie.push({ kids: new Map(), end: false, depth: trie[t].depth + 1 }); trie[t].kids.set(c, k); } t = k; } trie[t].end = true; }
      const off = [from]; for (let k = 1; k <= max; k++) off.push(g.state());          // off[k]: k letters written, off the trie
      for (let k = 1; k <= max; k++) { if (k < max) for (const c of set) g.tok(off[k], c, off[k + 1]); if (k >= min) g.eps(off[k], to); }
      const st = trie.map((_, i) => (i === 0 ? from : g.state()));
      trie.forEach((node, i) => {
        if (i > 0 && node.depth >= min && !node.end) g.eps(st[i], to);
        if (node.depth >= max) return;
        for (const c of i === 0 ? first : set) { const k = node.kids.get(c); if (k !== undefined) g.tok(st[i], c, st[k]); else g.tok(st[i], c, off[node.depth + 1]); }
      });
      if (min === 0) g.eps(from, to);
      return;
    }
    case 'int': {
      const lo = Math.ceil(n.min), hi = Math.floor(n.max);
      if (!Number.isSafeInteger(lo) || !Number.isSafeInteger(hi) || hi < lo) throw new Error('bad number range');
      if (lo < 0) {
        if (hi >= 0) compileInto(g, int(0, hi), from, to);
        const m = g.state(); g.tok(from, '-', m); compileInto(g, int(Math.max(1, -hi), -lo), m, to);
        return;
      }
      for (let len = String(lo).length; len <= String(hi).length; len++) {
        const a = String(Math.max(lo, len === 1 ? 0 : 10 ** (len - 1))), b = String(Math.min(hi, 10 ** len - 1));
        if (Number(a) > Number(b)) continue;
        // a fresh entry per length, so two lengths never share a state
        const memo = new Map(), entry = g.state();
        g.eps(from, entry);
        const node = (pos, tl, th) => {
          if (pos === len) return to;
          const key = pos * 4 + (tl ? 2 : 0) + (th ? 1 : 0);
          if (memo.has(key)) return memo.get(key);
          const s = pos === 0 ? entry : g.state(); memo.set(key, s);
          const dl = tl ? +a[pos] : 0, dh = th ? +b[pos] : 9;
          for (let d = dl; d <= dh; d++) g.tok(s, String(d), node(pos + 1, tl && d === +a[pos], th && d === +b[pos]));
          return s;
        };
        node(0, true, true);
      }
      return;
    }
    case 'words': {
      const list = [...new Set(n.list)];
      if (!list.length || list.length > LIMITS.words) throw new Error('bad word list');
      // a trie, then shared suffixes merged (a minimal acyclic automaton), so 10,000 numbers cost a few dozen states
      const trie = [{ kids: new Map(), end: false }];
      for (const w of list) { let t = 0; for (const c of w) { let k = trie[t].kids.get(c); if (k === undefined) { k = trie.length; trie.push({ kids: new Map(), end: false }); trie[t].kids.set(c, k); } t = k; } trie[t].end = true; }
      const sig = new Array(trie.length), classes = new Map(), cls = new Array(trie.length);
      const visit = (i) => { if (sig[i] !== undefined) return cls[i]; const parts = [...trie[i].kids].map(([c, k]) => c + '>' + visit(k)).sort(); sig[i] = (trie[i].end ? '1' : '0') + parts.join('|'); if (!classes.has(sig[i])) classes.set(sig[i], { rep: i, id: classes.size }); cls[i] = classes.get(sig[i]).id; return cls[i]; };
      visit(0);
      const stOf = new Map(), get = (c) => { if (!stOf.has(c)) stOf.set(c, g.state()); return stOf.get(c); };
      stOf.set(cls[0], from);
      for (const { rep: i, id } of classes.values()) { const s = get(id); if (trie[i].end) g.eps(s, to); for (const [c, k] of trie[i].kids) g.tok(s, c, get(cls[k])); }
      return;
    }
    case 'obj': {
      const props = n.props || [], a = g.state(), end = g.state(), memo = new Map();
      g.tok(from, n.open, a); g.tok(end, n.close, to);
      const rest = (i, first) => {
        const key = i * 2 + (first ? 1 : 0);
        if (memo.has(key)) return memo.get(key);
        const s = g.state(); memo.set(key, s);
        if (i === props.length) { g.eps(s, end); return s; }
        const p = props[i];
        compileInto(g, seq([lit((first ? '' : n.sep) + p.key), p.value]), s, rest(i + 1, false));
        if (!p.required) g.eps(s, rest(i + 1, first));
        return s;
      };
      g.eps(a, rest(0, true));
      return;
    }
    default: throw new Error('unknown grammar node');
  }
}

// compile(ir) → the machine: tokens, an epsilon-free automaton trimmed to live states (CSR edges), and L, the longest
// whole in tokens. Cells past the end of a shorter whole hold PAD (token 0).
function compile(ir) {
  const g = builder(), start = g.state(), acc = g.state();
  compileInto(g, ir, start, acc);
  const N = g.n;
  // epsilon closure of every state
  const clo = new Array(N);
  for (let s = 0; s < N; s++) {
    const seen = new Set([s]), st = [s];
    while (st.length) { const x = st.pop(); for (const y of g.epsA[x]) if (!seen.has(y)) { seen.add(y); st.push(y); } }
    clo[s] = seen;
  }
  // subset construction over the closures: a DETERMINISTIC automaton, so every valid grid is exactly one path (the sampler
  // then draws grids, not paths, and nothing is counted twice)
  const keyOf = (set) => [...set].sort((a, b) => a - b).join(',');
  const startSet = clo[start], keep = new Map([[keyOf(startSet), 0]]), order = [startSet];
  const out = [], fin = [];
  let edges = 0;
  for (let qi = 0; qi < order.length; qi++) {
    const byTok = new Map();
    let isFin = false;
    for (const u of order[qi]) { if (u === acc) isFin = true; for (const [t, v] of g.tokA[u]) { if (!byTok.has(t)) byTok.set(t, new Set()); for (const x of clo[v]) byTok.get(t).add(x); } }
    const es = [];
    for (const [t, set] of byTok) {
      const k = keyOf(set);
      if (!keep.has(k)) { if (order.length >= LIMITS.states) throw new Error('grammar too large: too many states'); keep.set(k, order.length); order.push(set); }
      es.push([t, keep.get(k)]);
    }
    edges += es.length;
    if (edges > LIMITS.edges) throw new Error('grammar too large: too many edges');
    out.push(es); fin.push(isFin);
  }
  let nS = order.length;
  // trim: only states that can still reach the end
  const co = new Uint8Array(nS); let changed = true;
  for (let s = 0; s < nS; s++) if (fin[s]) co[s] = 1;
  while (changed) { changed = false; for (let s = 0; s < nS; s++) if (!co[s] && out[s].some(([, v]) => co[v])) { co[s] = 1; changed = true; } }
  if (!co[0]) throw new Error('the grammar accepts nothing');
  const id = new Int32Array(nS).fill(-1); let k = 0;
  for (let s = 0; s < nS; s++) if (co[s]) id[s] = k++;
  // longest whole (the automaton is acyclic: every construct is bounded)
  const memo = new Int32Array(nS).fill(-2);
  const longest = (s) => {
    if (memo[s] === -3) throw new Error('the grammar has a loop');
    if (memo[s] !== -2) return memo[s];
    memo[s] = -3; let best = fin[s] ? 0 : -1;
    for (const [, v] of out[s]) if (co[v]) { const l = longest(v); if (l >= 0 && l + 1 > best) best = l + 1; }
    memo[s] = best; return best;
  };
  const L = longest(0);
  if (L < 1) throw new Error('the grammar only accepts the empty whole');
  if (L > LIMITS.L) throw new Error(`a whole can run to ${L} tokens; the limit is ${LIMITS.L}`);
  // PAD: every finishing state may write PAD into the PAD-sink; the sink writes PAD to the end of the grid
  const S = k + 1, SINK = k;
  const lists = Array.from({ length: S }, () => []);
  for (let s = 0; s < nS; s++) if (co[s]) { for (const [t, v] of out[s]) if (co[v]) lists[id[s]].push([t, id[v]]); if (fin[s]) lists[id[s]].push([0, SINK]); }
  lists[SINK].push([0, SINK]);
  const E = lists.reduce((a, l) => a + l.length, 0);
  if (E > LIMITS.edges) throw new Error('grammar too large: too many edges');
  const off = new Int32Array(S + 1), etok = new Int32Array(E), eto = new Int32Array(E);
  for (let s = 0, e = 0; s < S; s++) { off[s] = e; for (const [t, v] of lists[s].sort((x, y) => x[0] - y[0] || x[1] - y[1])) { etok[e] = t; eto[e] = v; e++; } off[s + 1] = e; }
  const final = new Uint8Array(S); for (let s = 0; s < nS; s++) if (co[s] && fin[s]) final[id[s]] = 1; final[SINK] = 1;
  const owner = new Int32Array(E); for (let s = 0; s < S; s++) for (let e = off[s]; e < off[s + 1]; e++) owner[e] = s;
  // incoming edges by target state (for sampling backwards through the lattice)
  const roff = new Int32Array(S + 1), redge = new Int32Array(E);
  for (let e = 0; e < E; e++) roff[eto[e] + 1]++;
  for (let s = 0; s < S; s++) roff[s + 1] += roff[s];
  const fill = roff.slice(0, S); for (let e = 0; e < E; e++) redge[fill[eto[e]]++] = e;
  // edges grouped by (state → state): a free-text cell has dozens of tokens leading to the same next state, so the lattice
  // walks groups (membership by bitset) and only looks at single tokens where a token's weight is needed. Groups with the
  // same token set share a set id, so a cell's weight sums are worked out once per distinct set.
  const Vn = g.tokens.length, Wd = (Vn + 31) >> 5, gl = [], setId = new Map(), sets = [];
  const goff = new Int32Array(S + 1);
  for (let s = 0; s < S; s++) {
    goff[s] = gl.length; const by = new Map();
    for (let e = off[s]; e < off[s + 1]; e++) { if (!by.has(eto[e])) by.set(eto[e], []); by.get(eto[e]).push(etok[e]); }
    for (const [v, toks] of by) { const k = toks.join(','); if (!setId.has(k)) { setId.set(k, sets.length); sets.push(toks); } gl.push([s, v, setId.get(k)]); }
  }
  goff[S] = gl.length;
  const G = gl.length, gfrom = new Int32Array(G), gto = new Int32Array(G), gset = new Int32Array(G);
  gl.forEach(([a, v, k], i) => { gfrom[i] = a; gto[i] = v; gset[i] = k; });
  const toff = new Int32Array(sets.length + 1); sets.forEach((t, i) => { toff[i + 1] = toff[i] + t.length; });
  const ttok = new Int32Array(toff[sets.length]), tbits = new Uint32Array(sets.length * Wd);
  sets.forEach((t, i) => { ttok.set(t, toff[i]); for (const x of t) tbits[i * Wd + (x >> 5)] |= 1 << (x & 31); });
  const rgoff = new Int32Array(S + 1), rgrp = new Int32Array(G);
  for (let i = 0; i < G; i++) rgoff[gto[i] + 1]++;
  for (let x = 0; x < S; x++) rgoff[x + 1] += rgoff[x];
  const gfill = rgoff.slice(0, S); for (let i = 0; i < G; i++) rgrp[gfill[gto[i]]++] = i;
  return { tokens: g.tokens.slice(), V: Vn, S, start: 0, final, off, etok, eto, owner, roff, redge, L, E, G, Wd, goff, gfrom, gto, gset, toff, ttok, tbits, rgoff, rgrp };
}

// ---- the lattice -------------------------------------------------------------------------------------------------------
// commit: Int32Array(L), -1 for a masked cell. F[i*S+s] = 1 when state s is reachable at cell i agreeing with every committed
// cell before i; B[i*S+s] = 1 when from s at cell i the grid can be finished agreeing with every committed cell from i on.
function lattice(m, commit) {
  const { S, L, final, goff, gto, gset, tbits, Wd } = m, has = (g, c) => (tbits[gset[g] * Wd + (c >> 5)] >>> (c & 31)) & 1;
  const F = new Uint8Array((L + 1) * S), B = new Uint8Array((L + 1) * S), act = [[m.start]];
  F[m.start] = 1;
  for (let i = 0; i < L; i++) {
    const c = commit[i], fn = (i + 1) * S, nx = [];
    for (const s of act[i]) for (let g = goff[s]; g < goff[s + 1]; g++) if (c < 0 || has(g, c)) { const v = gto[g]; if (!F[fn + v]) { F[fn + v] = 1; nx.push(v); } }
    act.push(nx);
  }
  // backward only over forward-reachable states: no other state is ever asked about
  for (const s of act[L]) B[L * S + s] = final[s];
  for (let i = L - 1; i >= 0; i--) {
    const c = commit[i], bi = i * S, bn = bi + S;
    for (const s of act[i]) for (let g = goff[s]; g < goff[s + 1]; g++) if ((c < 0 || has(g, c)) && B[bn + gto[g]]) { B[bi + s] = 1; break; }
  }
  return { F, B, act, has };
}
// alive needs only the forward half: is a finishing state reachable at the end, agreeing with every committed cell
function aliveOf(m, commit) {
  const { S, L, final, goff, gto, gset, tbits, Wd } = m;
  let cur = [m.start]; const seen = new Uint8Array(S);
  for (let i = 0; i < L; i++) {
    const c = commit[i], nx = [];
    seen.fill(0);
    for (const s of cur) for (let g = goff[s]; g < goff[s + 1]; g++) if (c < 0 || (tbits[gset[g] * Wd + (c >> 5)] >>> (c & 31)) & 1) { const v = gto[g]; if (!seen[v]) { seen[v] = 1; nx.push(v); } }
    if (!nx.length) return false;
    cur = nx;
  }
  return cur.some((s) => final[s] === 1);
}
// For left-to-right decoding: backTable(m) is the backward half with every cell masked (it never changes while cells are
// only committed on the left), so each next cell costs one step from the current states, not a whole lattice.
function backTableOf(m) { return lattice(m, new Int32Array(m.L).fill(-1)).B; }
function nextAllowedOf(m, Bt, states, i) {
  const { S, V, off, etok, eto } = m, A = new Uint8Array(V), bn = (i + 1) * S;
  for (const s of states) for (let e = off[s]; e < off[s + 1]; e++) if (Bt[bn + eto[e]]) A[etok[e]] = 1;
  return A;
}
function advanceOf(m, Bt, states, i, t) {
  const { S, off, etok, eto } = m, seen = new Uint8Array(S), out = [], bn = (i + 1) * S;
  for (const s of states) for (let e = off[s]; e < off[s + 1]; e++) if (etok[e] === t && Bt[bn + eto[e]] && !seen[eto[e]]) { seen[eto[e]] = 1; out.push(eto[e]); }
  return out;
}
// allowedOf(m, commit) → Uint8Array(L*V): 1 where the token may sit at that cell. A committed cell allows only its own
// token (when the grid is alive). All zeros when the committed cells already leave no valid whole.
function allowedOf(m, commit) {
  const { S, L, V, goff, gto, gset, tbits, Wd } = m, { B, act, has } = lattice(m, commit), A = new Uint8Array(L * V);
  if (!B[m.start]) return A;
  const bits = new Uint32Array(Wd);
  for (let i = 0; i < L; i++) {
    const c = commit[i], bi = i * S, bn = bi + S, ai = i * V;
    bits.fill(0);
    for (const s of act[i]) if (B[bi + s]) for (let g = goff[s]; g < goff[s + 1]; g++) if ((c < 0 || has(g, c)) && B[bn + gto[g]]) { if (c >= 0) bits[c >> 5] |= 1 << (c & 31); else for (let w = 0; w < Wd; w++) bits[w] |= tbits[gset[g] * Wd + w]; }
    for (let t = 0; t < V; t++) A[ai + t] = (bits[t >> 5] >>> (t & 31)) & 1;
  }
  return A;
}
// viterbiOf(m, commit, logp) → the highest-scoring valid grid that agrees with every committed cell (logp: Float32Array(L*V)
// of per-cell log-probabilities), or null when none exists. The sampler's greedy mode uses it.
function viterbiOf(m, commit, logp) {
  const { S, L, V, off, etok, eto, final } = m, NEG = -Infinity;
  let cur = new Float64Array(S).fill(NEG); cur[m.start] = 0;
  const back = new Int32Array(L * S).fill(-1);
  for (let i = 0; i < L; i++) {
    const c = commit[i], nx = new Float64Array(S).fill(NEG), bi = i * S;
    for (let s = 0; s < S; s++) {
      const sc = cur[s]; if (sc === NEG) continue;
      for (let e = off[s]; e < off[s + 1]; e++) {
        const t = etok[e]; if (c >= 0 && t !== c) continue;
        const lp = logp[i * V + t], v = sc + (Number.isFinite(lp) ? lp : -1e9), to = eto[e];
        if (v > nx[to]) { nx[to] = v; back[bi + to] = e; }
      }
    }
    cur = nx;
  }
  let best = -1, bv = NEG;
  for (let s = 0; s < S; s++) if (final[s] && cur[s] > bv) { bv = cur[s]; best = s; }
  if (best < 0) return null;
  // walk back: the edge into `best` at cell i came from the state whose edge list holds it
  const owner = m.owner, out = new Int32Array(L); let s = best;
  for (let i = L - 1; i >= 0; i--) { const e = back[i * S + s]; out[i] = etok[e]; s = owner[e]; }
  return out;
}
// sampleOf(m, commit, w, rng) → { grid, A } — ONE WHOLE VALID GRID drawn in proportion to the product of per-cell weights
// w (Float32Array(L*V), e.g. the network's probabilities), among every valid grid that agrees with the committed cells:
// forward filtering over the live lattice, then sampling backwards along incoming edges. A is the allowed table (as
// allowedOf). null when the committed cells leave no valid whole. Any subset of the grid it returns can be committed: the
// grid itself is a completion, so the remaining cells can always still be filled.
function sampleOf(m, commit, w, rng) {
  const { S, L, V, final, goff, gfrom, gto, gset, toff, ttok, tbits, Wd, rgoff, rgrp } = m, { F, B, act, has } = lattice(m, commit);
  if (!B[m.start]) return null;
  const A = new Uint8Array(L * V), alpha = new Float64Array((L + 1) * S), W = (i, t) => { const x = w[i * V + t]; return x > 1e-12 ? x : 1e-12; };
  const nSets = toff.length - 1, sums = new Float64Array(nSets), stamp = new Int32Array(nSets).fill(-1), bits = new Uint32Array(Wd);
  // the summed weight of one group's tokens at cell i (cached per distinct token set, per cell)
  const gw = (i, g, c) => { if (c >= 0) return W(i, c); const k = gset[g]; if (stamp[k] !== i) { let x = 0; for (let q = toff[k]; q < toff[k + 1]; q++) x += W(i, ttok[q]); sums[k] = x; stamp[k] = i; } return sums[k]; };
  alpha[m.start] = 1;
  for (let i = 0; i < L; i++) {
    const c = commit[i], ai = i * S, an = ai + S; let sum = 0;
    bits.fill(0);
    for (const s of act[i]) {
      const a = alpha[ai + s]; if (a === 0 || !B[ai + s]) continue;
      for (let g = goff[s]; g < goff[s + 1]; g++) {
        const v = gto[g]; if (!((c < 0 || has(g, c)) && B[an + v])) continue;
        const x = a * gw(i, g, c); alpha[an + v] += x; sum += x;
        if (c >= 0) bits[c >> 5] |= 1 << (c & 31); else for (let q = 0; q < Wd; q++) bits[q] |= tbits[gset[g] * Wd + q];
      }
    }
    for (const v of act[i + 1]) alpha[an + v] /= sum;
    for (let t = 0; t < V; t++) A[i * V + t] = (bits[t >> 5] >>> (t & 31)) & 1;
  }
  const pick = (n, weight) => { let tot = 0; for (let k = 0; k < n; k++) tot += weight(k); let u = rng() * tot; for (let k = 0; k < n; k++) { u -= weight(k); if (u <= 0) return k; } return n - 1; };
  const ends = act[L].filter((v) => final[v] && alpha[L * S + v] > 0);
  let cur = ends[pick(ends.length, (k) => alpha[L * S + ends[k]])];
  const grid = new Int32Array(L);
  for (let i = L - 1; i >= 0; i--) {
    const c = commit[i], gs = [], ws = [];
    for (let k = rgoff[cur]; k < rgoff[cur + 1]; k++) { const g = rgrp[k], u = gfrom[g]; if ((c < 0 || has(g, c)) && F[i * S + u] && alpha[i * S + u] > 0) { gs.push(g); ws.push(alpha[i * S + u] * gw(i, g, c)); } }
    const g = gs[pick(gs.length, (k) => ws[k])], set = gset[g];
    if (c >= 0) grid[i] = c;
    else { const n = toff[set + 1] - toff[set]; grid[i] = ttok[toff[set] + pick(n, (k) => W(i, ttok[toff[set] + k]))]; }
    cur = gfrom[g];
  }
  return { grid, A };
}
// accepts(m, tokens) → true when this whole grid is a valid whole of the grammar
function acceptsOf(m, tokens) {
  if (!tokens || tokens.length !== m.L) return false;
  for (let i = 0; i < m.L; i++) if (!(tokens[i] >= 0 && tokens[i] < m.V)) return false;
  return aliveOf(m, Int32Array.from(tokens));
}
// firstBad(m, tokens) → the first cell at which no valid whole agrees with the grid so far (-1 when the grid is valid)
function firstBadOf(m, tokens) {
  const { S, L, off, etok, eto } = m;
  let cur = new Uint8Array(S); cur[m.start] = 1;
  for (let i = 0; i < L; i++) {
    const nx = new Uint8Array(S); let any = false;
    for (let s = 0; s < S; s++) if (cur[s]) for (let e = off[s]; e < off[s + 1]; e++) if (etok[e] === tokens[i]) { nx[eto[e]] = 1; any = true; }
    if (!any) return i;
    cur = nx;
  }
  return -1;   // the automaton is trimmed: every state still alive after all L cells is a finishing one
}
// tokenize(m, text) → Int32Array(L) (PAD-filled) spelling the text along a path of the automaton, or null when the text is
// not a whole of the grammar. Used to read a stranger's examples into the grid.
function tokenizeOf(m, text) {
  const { S, off, etok, eto, tokens, L } = m, n = text.length;
  const seen = new Map(); seen.set('0:' + m.start, null);
  let layer = [[0, m.start]];
  for (let step = 0; step <= L && layer.length; step++) {
    const next = [];
    for (const [o, s] of layer) {
      if (o === n && m.final[s]) {
        const out = []; let key = o + ':' + s;
        while (seen.get(key)) { const [pk, t] = seen.get(key); out.push(t); key = pk; }
        out.reverse();
        if (out.length > L) return null;
        const g = new Int32Array(L); g.set(out); return g;
      }
      for (let e = off[s]; e < off[s + 1]; e++) {
        const t = etok[e]; if (t === 0) continue;
        const w = tokens[t];
        if (!text.startsWith(w, o)) continue;
        const key = (o + w.length) + ':' + eto[e];
        if (seen.has(key)) continue;
        seen.set(key, [o + ':' + s, t]); next.push([o + w.length, eto[e]]);
      }
    }
    layer = next;
  }
  return null;
}
function detokenizeOf(m, grid) { let s = ''; for (const t of grid) s += m.tokens[t] ?? ''; return s; }

// ---- the public boundary -------------------------------------------------------------------------------------------------
const isGrid = (m, a) => (a instanceof Int32Array || Array.isArray(a)) && a.length === m.L && Array.prototype.every.call(a, (t) => Number.isInteger(t) && t >= -1 && t < m.V);
const isMachine = (m) => !!m && typeof m === 'object' && m.off instanceof Int32Array && m.etok instanceof Int32Array && m.owner instanceof Int32Array && m.roff instanceof Int32Array && m.redge instanceof Int32Array && m.goff instanceof Int32Array && m.tbits instanceof Uint32Array && m.final instanceof Uint8Array && Number.isInteger(m.L) && m.L > 0 && Number.isInteger(m.S) && m.off.length === m.S + 1;
/** compileGrammar(ir) → { machine } or { error: '…' } — never throws */
export function compileGrammar(ir) {
  try { return { machine: compile(ir) }; } catch (e) { return { error: String(e && e.message || e) }; }
}
export function alive(m, commit) { return isMachine(m) && isGrid(m, commit) ? aliveOf(m, Int32Array.from(commit)) : false; }
export function allowed(m, commit) { return isMachine(m) && isGrid(m, commit) ? allowedOf(m, Int32Array.from(commit)) : null; }
export function viterbi(m, commit, logp) { return isMachine(m) && isGrid(m, commit) && logp && logp.length === m.L * m.V ? viterbiOf(m, Int32Array.from(commit), logp) : null; }
/** sample(m, commit, w, rng) → { grid, A } or null — see sampleOf */
export function sample(m, commit, w, rng) { return isMachine(m) && isGrid(m, commit) && w && w.length === m.L * m.V && typeof rng === 'function' ? sampleOf(m, Int32Array.from(commit), w, rng) : null; }
export function accepts(m, tokens) { return isMachine(m) && isGrid(m, tokens) ? acceptsOf(m, tokens) : false; }
export function firstBad(m, tokens) { return isMachine(m) && isGrid(m, tokens) ? firstBadOf(m, tokens) : 0; }
export function tokenize(m, text) { return isMachine(m) && typeof text === 'string' ? tokenizeOf(m, text) : null; }
/** backTable(m) → the all-masked backward table; nextAllowed(m, Bt, states, i) → Uint8Array(V); advance(m, Bt, states, i, t) → states */
export function backTable(m) { return isMachine(m) ? backTableOf(m) : null; }
const statesOk = (m, st) => Array.isArray(st) && st.every((s) => Number.isInteger(s) && s >= 0 && s < m.S);
export function nextAllowed(m, Bt, states, i) { return isMachine(m) && Bt instanceof Uint8Array && Bt.length === (m.L + 1) * m.S && statesOk(m, states) && Number.isInteger(i) && i >= 0 && i < m.L ? nextAllowedOf(m, Bt, states, i) : null; }
export function advance(m, Bt, states, i, t) { return isMachine(m) && Bt instanceof Uint8Array && Bt.length === (m.L + 1) * m.S && statesOk(m, states) && Number.isInteger(i) && i >= 0 && i < m.L && Number.isInteger(t) ? advanceOf(m, Bt, states, i, t) : null; }
export function detokenize(m, grid) { return isMachine(m) && isGrid(m, grid) ? detokenizeOf(m, grid) : null; }
