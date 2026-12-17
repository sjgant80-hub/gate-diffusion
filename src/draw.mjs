// draw.mjs — the LATTICE DRAW as a batch: for N grids at once, one whole valid grid each, drawn in proportion to the
// network's per-cell probabilities among every grid the gate allows (forward filtering over the gate's lattice, then
// sampling backwards). This is the same draw as grammar.mjs's sample(), laid out the way a graphics chip runs it: every
// grid is one workgroup, every state and every cell of a phase is worked on in parallel, and only the finished grid comes
// back. page/gpu.mjs runs THIS algorithm in WGSL, phase for phase; drawRef below is the same algorithm in JavaScript, the
// specification the GPU is checked against when it starts (and the CPU's stand-in in tests).
//   packMachine(m)                      → { u32: Uint32Array, o: offsets } — the machine as one buffer (uploaded once)
//   scratchLayout(m, n)                 → sizes of the per-call scratch for n grids
//   drawRef(m, commits, logits, temp, seeds) → [{ grid: Int32Array, conf: Float32Array, choices: Uint32Array, bad: Uint8Array }]
//   unif(seed, k)                       → the k-th uniform in [0, 1) of a grid's stream (24-bit, exact in f32)
// Phases (the same in WGSL): A softmax per masked cell (and its argmax) · B the summed weight of every token set at every
// cell · C backward reachability (a bitset per cell) · D forward weights, normalised per cell, and the allowed tokens per
// cell · E1 one thread walks back choosing a state edge per cell · E2 every cell picks its token within that edge's set ·
// F per cell: how many tokens the gate allowed, the chosen token's share among them, and whether the network's own
// favourite was one the gate forbids.
// Pure and total: malformed input returns null.

export const pcg = (x) => {
  const s = (Math.imul(x >>> 0, 747796405) + 2891336453) >>> 0;
  const w = Math.imul(((s >>> (((s >>> 28) + 4) >>> 0)) ^ s) >>> 0, 277803737) >>> 0;
  return ((w >>> 22) ^ w) >>> 0;
};
export const unif = (seed, k) => (pcg((seed ^ pcg(k >>> 0)) >>> 0) >>> 8) / 16777216;
export const MIN_W = 1e-12;

const isM = (m) => !!m && m.goff instanceof Int32Array && m.rgoff instanceof Int32Array && m.toff instanceof Int32Array && m.tbits instanceof Uint32Array && m.final instanceof Uint8Array && Number.isInteger(m.L) && Number.isInteger(m.S) && Number.isInteger(m.V);

/** packMachine(m) → the machine's tables in one Uint32Array, with each table's offset (in words) */
export function packMachine(m) {
  if (!isM(m)) return null;
  const nSets = m.toff.length - 1, parts = [['final', m.final], ['goff', m.goff], ['gto', m.gto], ['gset', m.gset], ['gfrom', m.gfrom], ['rgoff', m.rgoff], ['rgrp', m.rgrp], ['toff', m.toff], ['ttok', m.ttok], ['tbits', m.tbits]];
  const o = { S: m.S, L: m.L, V: m.V, Wd: m.Wd, G: m.G, nSets, start: m.start, Sw: (m.S + 31) >> 5 };
  let n = 0; for (const [k, a] of parts) { o[k] = n; n += a.length; }
  const u32 = new Uint32Array(n);
  for (const [k, a] of parts) u32.set(a, o[k]);
  return { u32, o };
}
/** scratchLayout(m, n) → { f: { w, sums, alpha, total }, u: { bt, abits, egrp, amax, total } } in words, for n grids */
export function scratchLayout(m, n) {
  if (!isM(m) || !Number.isInteger(n) || n < 1) return null;
  const { L, V, S, Wd } = m, nSets = m.toff.length - 1, Sw = (S + 31) >> 5;
  const per = { w: L * V, sums: L * nSets, alpha: (L + 1) * S, bt: (L + 1) * Sw, abits: L * Wd, egrp: L, amax: L };
  const f = { w: 0, sums: n * per.w, alpha: n * (per.w + per.sums) }; f.total = n * (per.w + per.sums + per.alpha);
  const u = { bt: 0, abits: n * per.bt, egrp: n * (per.bt + per.abits), amax: n * (per.bt + per.abits + per.egrp) }; u.total = n * (per.bt + per.abits + per.egrp + per.amax);
  return { f, u, per, bytes: 4 * (f.total + u.total) };
}

// the reference draw: one grid at a time, phase by phase, exactly as each WGSL workgroup runs it
function drawOne(m, c, lg, temp, seed) {
  const { L, V, S, Wd, final, goff, gto, gset, gfrom, rgoff, rgrp, toff, ttok, tbits } = m, nSets = toff.length - 1;
  const has = (g, t) => (tbits[gset[g] * Wd + (t >> 5)] >>> (t & 31)) & 1;
  // A: softmax (unrestricted, at temperature) of every masked cell; argmax of every cell's logits
  const w = new Float64Array(L * V), amax = new Int32Array(L);
  for (let i = 0; i < L; i++) {
    let am = 0; for (let t = 1; t < V; t++) if (lg[i * V + t] > lg[i * V + am]) am = t;
    amax[i] = am;
    if (c[i] >= 0) continue;
    let mx = -Infinity; for (let t = 0; t < V; t++) mx = Math.max(mx, lg[i * V + t] / temp);
    let s = 0; for (let t = 0; t < V; t++) { const e = Math.exp(lg[i * V + t] / temp - mx); w[i * V + t] = e; s += e; }
    for (let t = 0; t < V; t++) w[i * V + t] = Math.max(w[i * V + t] / s, MIN_W);
  }
  // B: summed weight of every token set at every masked cell
  const sums = new Float64Array(L * nSets);
  for (let i = 0; i < L; i++) if (c[i] < 0) for (let k = 0; k < nSets; k++) { let x = 0; for (let q = toff[k]; q < toff[k + 1]; q++) x += w[i * V + ttok[q]]; sums[i * nSets + k] = x; }
  const gw = (i, g) => (c[i] >= 0 ? 1 : sums[i * nSets + gset[g]]);
  // C: backward reachability
  const B = new Uint8Array((L + 1) * S);
  for (let s = 0; s < S; s++) B[L * S + s] = final[s];
  for (let i = L - 1; i >= 0; i--) for (let s = 0; s < S; s++) { let b = 0; for (let g = goff[s]; g < goff[s + 1] && !b; g++) if ((c[i] < 0 || has(g, c[i])) && B[(i + 1) * S + gto[g]]) b = 1; B[i * S + s] = b; }
  if (!B[m.start]) return null;
  // D: forward weights by target state (no two threads write one state), normalised per cell; allowed tokens per cell
  const alpha = new Float64Array((L + 1) * S), A = new Uint32Array(L * Wd);
  alpha[m.start] = 1;
  for (let i = 0; i < L; i++) {
    let sum = 0;
    for (let v = 0; v < S; v++) {
      let a = 0;
      if (B[(i + 1) * S + v]) for (let k = rgoff[v]; k < rgoff[v + 1]; k++) {
        const g = rgrp[k], u = gfrom[g], au = alpha[i * S + u];
        if (!(au > 0) || !B[i * S + u] || (c[i] >= 0 && !has(g, c[i]))) continue;
        a += au * gw(i, g);
        if (c[i] >= 0) A[i * Wd + (c[i] >> 5)] |= 1 << (c[i] & 31); else for (let q = 0; q < Wd; q++) A[i * Wd + q] |= tbits[gset[g] * Wd + q];
      }
      alpha[(i + 1) * S + v] = a; sum += a;
    }
    for (let v = 0; v < S; v++) alpha[(i + 1) * S + v] /= sum;
  }
  // E1: walk back, one state edge per cell
  const pick = (n, wt, u) => { let tot = 0; for (let k = 0; k < n; k++) tot += wt(k); let x = u * tot; for (let k = 0; k < n; k++) { x -= wt(k); if (x <= 0) return k; } return n - 1; };
  const ends = []; for (let v = 0; v < S; v++) if (final[v] && alpha[L * S + v] > 0) ends.push(v);
  let cur = ends[pick(ends.length, (k) => alpha[L * S + ends[k]], unif(seed, 0x7fffff))];
  const egrp = new Int32Array(L);
  for (let i = L - 1; i >= 0; i--) {
    const gs = [];
    for (let k = rgoff[cur]; k < rgoff[cur + 1]; k++) { const g = rgrp[k], u = gfrom[g]; if ((c[i] < 0 || has(g, c[i])) && alpha[i * S + u] > 0) gs.push(g); }
    const g = gs[pick(gs.length, (k) => alpha[i * S + gfrom[gs[k]]] * gw(i, gs[k]), unif(seed, 2 * i + 1))];
    egrp[i] = g; cur = gfrom[g];
  }
  // E2: every cell's token within its edge's set; F: choices, share, forbidden favourite
  const grid = new Int32Array(L), conf = new Float32Array(L), choices = new Uint32Array(L), bad = new Uint8Array(L);
  for (let i = 0; i < L; i++) {
    const set = gset[egrp[i]], n = toff[set + 1] - toff[set];
    grid[i] = c[i] >= 0 ? c[i] : ttok[toff[set] + pick(n, (k) => w[i * V + ttok[toff[set] + k]], unif(seed, 2 * i + 2))];
    let ch = 0; for (let q = 0; q < Wd; q++) { let x = A[i * Wd + q]; while (x) { x &= x - 1; ch++; } }
    choices[i] = ch;
    const inA = (t) => (A[i * Wd + (t >> 5)] >>> (t & 31)) & 1;
    bad[i] = inA(amax[i]) ? 0 : 1;
    if (ch === 1) { conf[i] = 1; continue; }
    let mx = -Infinity; for (let t = 0; t < V; t++) if (inA(t)) mx = Math.max(mx, lg[i * V + t] / temp);
    let s = 0; for (let t = 0; t < V; t++) if (inA(t)) s += Math.exp(lg[i * V + t] / temp - mx);
    conf[i] = Math.exp(lg[i * V + grid[i]] / temp - mx) / s;
  }
  return { grid, conf, choices, bad };
}

/** drawRef(m, commits, logits, temp, seeds) → one result per grid (null for a grid the committed cells leave no whole) */
export function drawRef(m, commits, logits, temp, seeds) {
  if (!isM(m) || !Array.isArray(commits) || !Array.isArray(seeds) || seeds.length !== commits.length || !(temp > 0)) return null;
  const { L, V } = m;
  if (!logits || logits.length !== commits.length * L * V) return null;
  if (!commits.every((c) => c && c.length === L && Array.prototype.every.call(c, (t) => Number.isInteger(t) && t >= -1 && t < V))) return null;
  return commits.map((c, r) => drawOne(m, c, logits.subarray(r * L * V, (r + 1) * L * V), temp, seeds[r] >>> 0));
}
