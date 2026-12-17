// diffuse.mjs — gate-constrained discrete diffusion: training, the 8-step parallel sampler, and the two baselines it is
// measured against (the same network decoding one cell at a time, left to right; and the same network with the gate off).
//
// Training (masked, "absorbing-state" diffusion): take a valid example, hide a random fraction of its cells behind MASK, and
// teach the network to say what was hidden — scored only over the tokens the GATE allows in each hidden cell, so no capacity
// is spent learning syntax the gate already guarantees.
// Sampling: every cell starts as noise (MASK). Each of the 8 steps runs the network ONCE over the whole grid; every masked
// cell gets a proposal at the same time, and the gate turns them into one whole valid grid (a draw over its lattice). The
// surest cells of that grid are kept, the rest re-masked and denoised again next step; a cell the gate leaves only one
// choice for is always among the surest. The eighth step keeps everything. So every grid that leaves this file is valid.
import { mulberry32 } from '../vendor/stitch/kernel.mjs';
import { adamStep, lrAt } from '../vendor/stitch/nn.mjs';
import { allowed, viterbi, sample, backTable, nextAllowed, advance, accepts } from './grammar.mjs';
import { denoiserForward, denoiserBackward, denoiserParams } from './denoiser.mjs';

// how many choice cells should be settled once step s of S is done (a cosine schedule: few early, many late)
export function scheduleCount(total, s, S) {
  if (!(total > 0) || !(S > 0)) return 0;
  if (s >= S) return total;
  return Math.min(total, Math.max(1, Math.ceil(total * (1 - Math.cos((Math.PI / 2) * (s / S))))));
}
// gate-restricted softmax of one cell's logits: probabilities over the allowed tokens only (others 0)
export function restrictedProbs(logits, off, V, A, aOff, temp = 1) {
  const p = new Float64Array(V); let mx = -Infinity;
  for (let t = 0; t < V; t++) if (A[aOff + t]) { const z = logits ? logits[off + t] / temp : 0; if (z > mx) mx = z; }
  if (mx === -Infinity) return p;
  let s = 0;
  for (let t = 0; t < V; t++) if (A[aOff + t]) { p[t] = Math.exp((logits ? logits[off + t] / temp : 0) - mx); s += p[t]; }
  for (let t = 0; t < V; t++) p[t] /= s;
  return p;
}
const draw = (p, rng) => { let u = rng(), last = -1; for (let t = 0; t < p.length; t++) if (p[t] > 0) { last = t; u -= p[t]; if (u <= 0) return t; } return last; };

const masked = (commit) => { const out = []; for (let i = 0; i < commit.length; i++) if (commit[i] < 0) out.push(i); return out; };
const inputIds = (commits, L, MASK) => { const ids = new Int32Array(commits.length * L); commits.forEach((c, r) => { for (let i = 0; i < L; i++) ids[r * L + i] = c[i] >= 0 ? c[i] : MASK; }); return ids; };

// diffuseGrids(be, net, m, N, opt) → { grids, stats, trace } — N grids minted at once, in opt.steps (default 8) steps.
// Each step, per grid: the network's probabilities for every cell (one pass for all N grids), then the gate draws ONE whole
// valid grid in proportion to them (sample() in grammar.mjs); the surest of its open cells are committed and the rest are
// re-masked for the next step. A proposal the network would have made that the gate forbids is counted as re-masked.
// opt.greedy takes the single best valid grid (Viterbi) instead of a draw. net = null samples uniformly within the gate
// (the "gate alone" baseline). opt.gate = false switches the gate off (the "network alone" baseline: its grids are NOT
// guaranteed and are judged like any other).
export async function diffuseGrids(be, net, m, N, opt = {}) {
  const S = opt.steps || 8, temp = opt.temp || 1, gate = opt.gate !== false, rng = mulberry32((opt.seed >>> 0) || 7), { L, V } = m;
  const commits = Array.from({ length: N }, () => new Int32Array(L).fill(-1));
  const stats = { forwards: 0, gateRemasks: 0, forced: 0, steps: S };
  const trace = [], choiceTotal = new Array(N).fill(-1), choiceDone = new Array(N).fill(0);
  const useBatch = opt.gpuDraw !== false && !!be && typeof be.draw === 'function';
  stats.batchDraws = 0; stats.drawFallbacks = 0; stats.draw = useBatch && gate && !opt.greedy ? 'batch' : 'cpu';
  let s = 1;
  // cells the gate leaves one token for are filled free; the schedule spends its budget on cells with a real choice
  const commitStep = (r, props) => {
    const c = commits[r];
    if (choiceTotal[r] < 0) choiceTotal[r] = props.filter((x) => !x[3]).length;
    const free = props.filter((x) => x[3]), open = props.filter((x) => !x[3]).sort((a, b) => b[2] - a[2]);
    const want = s === S ? open.length : Math.min(open.length, Math.max(1, scheduleCount(choiceTotal[r], s, S) - choiceDone[r]));
    for (const [i, y] of free) { c[i] = y; stats.forced++; }
    for (const [i, y] of open.slice(0, want)) { c[i] = y; choiceDone[r]++; }
  };
  for (; s <= S; s++) {
    let logits = null;
    if (net) { const out = await denoiserForward(be, net, inputIds(commits, L, V), N); if (!out) throw Object.assign(new Error('the network could not run'), { fatal: true }); logits = out.logits; stats.forwards++; }
    const events = [];
    // the lattice draw for every grid at once on the backend (the graphics chip), when it offers one: each grid it returns is
    // re-checked here (it must agree with every committed cell and be a whole the gate accepts); a grid that is not is
    // drawn again on the CPU, and counted
    let batch = null;
    if (gate && !opt.greedy && useBatch) {
      const seeds = commits.map(() => Math.floor(rng() * 4294967296) >>> 0);
      batch = await be.draw(m, commits, logits || new Float32Array(N * L * V), temp, seeds);
      stats.batchDraws++;
    }
    for (let r = 0; r < N; r++) {
      const c = commits[r], cells = masked(c);
      if (!cells.length) continue;
      const got = batch && batch[r];
      if (got && accepts(m, got.grid) && c.every((t, i) => t < 0 || t === got.grid[i])) {
        const props = [];
        for (const i of cells) {
          if (logits && got.bad[i]) { stats.gateRemasks++; if (r === 0) { let am = 0; for (let t = 1; t < V; t++) if (logits[(r * L + i) * V + t] > logits[(r * L + i) * V + am]) am = t; events.push({ cell: i, kind: 'gate', token: am }); } }
          props.push([i, got.grid[i], (got.choices[i] === 1 ? 1 : got.conf[i]) + rng() * 1e-6, got.choices[i] === 1]);
        }
        commitStep(r, props);
        continue;
      }
      if (batch) stats.drawFallbacks++;
      if (!gate) {
        const want = s === S ? cells.length : Math.max(1, scheduleCount(L, s, S) - (L - cells.length));
        const props = cells.map((i) => { const p = restrictedProbs(logits, (r * L + i) * V, V, new Uint8Array(V).fill(1), 0, temp), y = draw(p, rng); return [i, y, p[y]]; }).sort((a, b) => b[2] - a[2]);
        for (const [i, y] of props.slice(0, want)) c[i] = y;
        continue;
      }
      // per-cell probabilities (uniform without a network), then one whole valid grid from the gate
      const w = new Float32Array(L * V).fill(1);
      if (logits) for (const i of cells) { const p = restrictedProbs(logits, (r * L + i) * V, V, new Uint8Array(V).fill(1), 0, temp); for (let t = 0; t < V; t++) w[i * V + t] = p[t]; }
      let grid, A;
      if (opt.greedy) { A = allowed(m, c); const lp = new Float32Array(L * V); for (let q = 0; q < lp.length; q++) lp[q] = Math.log(Math.max(w[q], 1e-12)); grid = viterbi(m, c, lp); }
      else { const sm = sample(m, c, w, rng); grid = sm && sm.grid; A = sm && sm.A; }
      if (!grid) throw Object.assign(new Error('the gate found no valid grid'), { fatal: true });
      const props = [];
      for (const i of cells) {
        let choices = 0; for (let t = 0; t < V; t++) choices += A[i * V + t];
        if (logits) { let am = 0; for (let t = 1; t < V; t++) if (logits[(r * L + i) * V + t] > logits[(r * L + i) * V + am]) am = t; if (!A[i * V + am]) { stats.gateRemasks++; if (r === 0) events.push({ cell: i, kind: 'gate', token: am }); } }
        const p = choices === 1 ? 1 : restrictedProbs(logits, (r * L + i) * V, V, A, i * V, temp)[grid[i]];
        props.push([i, grid[i], p + rng() * 1e-6, choices === 1]);
      }
      commitStep(r, props);
    }
    trace.push({ step: s, grid: Int32Array.from(commits[0]), events });
    if (opt.onStep) await opt.onStep(s, commits, events);
  }
  return { grids: commits, stats, trace };
}

// autoregressive(be, net, m, N, opt) → { grids, stats } — the SAME network and the SAME gate, one cell at a time, left to
// right, given the gate's fastest form for that order: one step from the current automaton states per cell (no lattice),
// and a cell with only one allowed token is written free, without asking the network.
export async function autoregressive(be, net, m, N, opt = {}) {
  const temp = opt.temp || 1, rng = mulberry32((opt.seed >>> 0) || 11), { L, V } = m, Bt = backTable(m);
  const commits = Array.from({ length: N }, () => new Int32Array(L).fill(-1)), states = Array.from({ length: N }, () => [m.start]);
  const stats = { forwards: 0, forced: 0 };
  for (let i = 0; i < L; i++) {
    const need = [];
    for (let r = 0; r < N; r++) {
      const A = nextAllowed(m, Bt, states[r], i); let only = -1, c = 0;
      for (let t = 0; t < V && c < 2; t++) if (A[t]) { only = t; c++; }
      if (c === 1) { commits[r][i] = only; states[r] = advance(m, Bt, states[r], i, only); stats.forced++; } else need.push([r, A]);
    }
    if (!need.length) continue;
    const out = await denoiserForward(be, net, inputIds(commits, L, V), N); if (!out) throw Object.assign(new Error('the network could not run'), { fatal: true });
    stats.forwards++;
    for (const [r, A] of need) {
      const p = restrictedProbs(out.logits, (r * L + i) * V, V, A, 0, temp), y = draw(p, rng);
      commits[r][i] = y; states[r] = advance(m, Bt, states[r], i, y);
    }
    if (opt.onStep) await opt.onStep(i, commits);
  }
  return { grids: commits, stats };
}

// one training batch: hide cells, score the network only over what the gate allows there, step AdamW
export async function trainStep(be, net, m, grids, rng, step, opt = {}) {
  const B = Math.min(opt.batch || 32, grids.length), { L, V } = m, ids = new Int32Array(B * L), targets = [];
  for (let b = 0; b < B; b++) {
    const g = grids[Math.floor(rng() * grids.length)], rate = 0.05 + 0.95 * rng(), c = Int32Array.from(g);
    let any = false;
    for (let i = 0; i < L; i++) if (rng() < rate) { c[i] = -1; any = true; }
    if (!any) c[Math.floor(rng() * L)] = -1;
    const A = allowed(m, c);
    for (let i = 0; i < L; i++) { ids[b * L + i] = c[i] >= 0 ? c[i] : V; if (c[i] < 0) targets.push([b, i, g[i], A]); }
  }
  const out = await denoiserForward(be, net, ids, B); if (!out) throw Object.assign(new Error('the network could not run'), { fatal: true });
  const dl = new Float32Array(out.logits.length); let loss = 0, n = 0;
  for (const [b, i, y, A] of targets) {
    const off = (b * L + i) * V, p = restrictedProbs(out.logits, off, V, A, i * V, 1);
    let choices = 0; for (let t = 0; t < V; t++) if (A[i * V + t]) choices++;
    if (choices < 2) continue;
    loss -= Math.log(Math.max(p[y], 1e-12)); n++;
    for (let t = 0; t < V; t++) if (A[i * V + t]) dl[off + t] = p[t] - (t === y ? 1 : 0);
  }
  if (!n) return 0;
  for (let q = 0; q < dl.length; q++) dl[q] /= n;
  const ps = denoiserParams(net); for (const p of ps) p.g.fill(0);
  await denoiserBackward(be, net, out.cache, dl);
  adamStep(ps, step, { lr: lrAt(step - 1, opt.total || 1000, opt.lr || 3e-3, opt.warm ?? 30), wd: 0.01, clip: 1 });
  return loss / n;
}
// train(be, net, m, grids, opt) → { steps, seconds, curve } — stops at opt.steps or opt.seconds, whichever comes first
export async function train(be, net, m, grids, opt = {}) {
  const rng = mulberry32((opt.seed >>> 0) || 3), maxSteps = opt.steps || 1000, maxMs = (opt.seconds || Infinity) * 1000, now = opt.now || (() => Date.now());
  const t0 = now(), curve = [];
  let step = 0;
  if (!Array.isArray(grids) || !grids.length) return { steps: 0, seconds: 0, curve };
  while (step < maxSteps && now() - t0 < maxMs && !(opt.stop && opt.stop())) {
    step++;
    const loss = await trainStep(be, net, m, grids, rng, step, { ...opt, total: maxSteps });
    curve.push(loss);
    if (opt.onStep) await opt.onStep(step, loss);
  }
  return { steps: step, seconds: (now() - t0) / 1000, curve };
}

// heldOut(be, net, m, grids, opt) → { model, uniform, cells } — nats per choice cell on examples the network never saw,
// every example with the same seeded half of its cells hidden; uniform = what a sampler that only knows the gate pays
export async function heldOut(be, net, m, grids, opt = {}) {
  const rng = mulberry32((opt.seed >>> 0) || 5), { L, V } = m, rate = opt.rate || 0.5;
  let model = 0, uniform = 0, cells = 0;
  for (let k = 0; k < grids.length; k += 32) {
    const chunk = grids.slice(k, k + 32), B = chunk.length, ids = new Int32Array(B * L), rows = [];
    chunk.forEach((g, b) => { const c = Int32Array.from(g); for (let i = 0; i < L; i++) if (rng() < rate) c[i] = -1; rows.push([c, allowed(m, c)]); for (let i = 0; i < L; i++) ids[b * L + i] = c[i] >= 0 ? c[i] : V; });
    const out = net ? await denoiserForward(be, net, ids, B) : null;
    chunk.forEach((g, b) => {
      const [c, A] = rows[b];
      for (let i = 0; i < L; i++) {
        if (c[i] >= 0) continue;
        let choices = 0; for (let t = 0; t < V; t++) if (A[i * V + t]) choices++;
        if (choices < 2) continue;
        const p = restrictedProbs(out ? out.logits : null, (b * L + i) * V, V, A, i * V, 1);
        model -= Math.log(Math.max(p[g[i]], 1e-12)); uniform += Math.log(choices); cells++;
      }
    });
  }
  return cells ? { model: model / cells, uniform: uniform / cells, cells } : { model: 0, uniform: 0, cells: 0 };
}
