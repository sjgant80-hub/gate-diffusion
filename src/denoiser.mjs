// denoiser.mjs — the network that looks at the whole grid at once and says, for EVERY cell in parallel, what token belongs
// there. Built on platonic-stitch's gated engine (vendor/stitch/nn.mjs: Linear layers with hand-written backprop, AdamW):
// every matrix product goes through one gemm() that the CPU or WebGPU supplies, so the same code trains in Node and in the
// browser's graphics chip.
//   x_i   = E[token_i] + P[i]                                   token + position (masked cells carry the MASK token)
//   g     = ReLU(W1 · flatten(x))  →  G = Wg · g                 one global reading of the whole grid
//   u_i   = ReLU(Wl · [x_{i-2} … x_{i+2}] + G)                   each cell's neighbourhood plus the global reading
//   a_i   = Σ_j softmax_j(q_i · k_j / √A) v_j,  [q|k|v] = Wqkv · u   one self-attention head: any cell can read any other
//                                                                (copying a name declared 20 cells earlier needs this)
//   h_i   = u_i + ReLU(W2 · u_i) + Wa · a_i                      one more layer and the attention, residual
//   z_i   = Wo · h_i                                             logits over the grammar's tokens, for every cell at once
// Pure: no DOM, no I/O. Malformed input at the exported edge yields null.
import { mulberry32 } from '../vendor/stitch/kernel.mjs';
import { initLinear, makeEmbedding, embedBackward, linearForward } from '../vendor/stitch/nn.mjs';

export const DEFAULT_SIZE = Object.freeze({ d: 24, H: 192, D: 128, win: 2, A: 32 });

function make(cfg) {
  const c = { ...DEFAULT_SIZE, ...cfg }, rng = mulberry32((c.seed >>> 0) || 1);
  const W = 2 * c.win + 1;
  const net = { cfg: c, E: makeEmbedding(rng, c.V + 1, c.d), P: new Float32Array(c.L * c.d), gP: new Float32Array(c.L * c.d),
    W1: initLinear(rng, c.L * c.d, c.H), Wg: initLinear(rng, c.H, c.D), Wl: initLinear(rng, W * c.d, c.D), W2: initLinear(rng, c.D, c.D), Wo: initLinear(rng, c.D, c.V),
    Wqkv: initLinear(rng, c.D, 3 * c.A), Wa: initLinear(rng, c.A, c.D) };
  for (let i = 0; i < net.Wa.W.length; i++) net.Wa.W[i] *= 0.5;
  for (let i = 0; i < net.P.length; i++) net.P[i] = (rng() - 0.5) * 0.2;
  for (let i = 0; i < net.Wo.W.length; i++) net.Wo.W[i] *= 0.5;
  return net;
}
function params(net) {
  const ps = [{ w: net.E.E, g: net.E.gE, decay: false }, { w: net.P, g: net.gP, decay: false }];
  for (const k of LAYERS) { ps.push({ w: net[k].W, g: net[k].gW, decay: true }); ps.push({ w: net[k].b, g: net[k].gb, decay: false }); }
  return ps;
}
const LAYERS = ['W1', 'Wg', 'Wl', 'W2', 'Wo', 'Wqkv', 'Wa'];
// one attention head per grid: P_b = softmax(Q_b K_bᵀ / √A), O_b = P_b V_b. QKV holds each cell's [q | k | v] (3A wide).
function attend(QKV, B, L, A) {
  const P = new Float32Array(B * L * L), O = new Float32Array(B * L * A), sc = 1 / Math.sqrt(A), W3 = 3 * A;
  for (let b = 0; b < B; b++) for (let i = 0; i < L; i++) {
    const qi = (b * L + i) * W3, oi = (b * L + i) * A, pr = (b * L + i) * L; let mx = -Infinity;
    for (let j = 0; j < L; j++) { const kj = (b * L + j) * W3 + A; let x = 0; for (let a = 0; a < A; a++) x += QKV[qi + a] * QKV[kj + a]; x *= sc; P[pr + j] = x; if (x > mx) mx = x; }
    let sum = 0; for (let j = 0; j < L; j++) { const e = Math.exp(P[pr + j] - mx); P[pr + j] = e; sum += e; }
    for (let j = 0; j < L; j++) { P[pr + j] /= sum; const p = P[pr + j], vj = (b * L + j) * W3 + 2 * A; for (let a = 0; a < A; a++) O[oi + a] += p * QKV[vj + a]; }
  }
  return { P, O };
}
// a Linear layer's backward with its two products issued together, so on a GPU their round trips overlap. The same maths
// as the engine's own layer backward: accumulates gW and gb into the layer, returns dX.
async function back(be, Ly, x, dy, B) {
  const [gW, dX] = await Promise.all([be.gemm(x, dy, Ly.nIn, B, Ly.nOut, true, false), be.gemm(dy, Ly.W, B, Ly.nOut, Ly.nIn, false, true)]);
  for (let i = 0; i < gW.length; i++) Ly.gW[i] += gW[i];
  for (let i = 0; i < B; i++) for (let j = 0; j < Ly.nOut; j++) Ly.gb[j] += dy[i * Ly.nOut + j];
  return dX;
}
const relu = (x) => { const y = new Float32Array(x.length); for (let i = 0; i < x.length; i++) y[i] = x[i] > 0 ? x[i] : 0; return y; };

// forward(be, net, ids Int32Array(B*L), B) → { logits Float32Array(B*L*V), cache }
async function forward(be, net, ids, B) {
  const { L, d, D, V, win } = net.cfg, W = 2 * win + 1, R = B * L;
  const X = new Float32Array(R * d);
  for (let r = 0; r < R; r++) { const t = ids[r], i = r % L, o = r * d, e = t * d, p = i * d; for (let j = 0; j < d; j++) X[o + j] = net.E.E[e + j] + net.P[p + j]; }
  const pre1 = await linearForward(be, net.W1, X, B), g = relu(pre1);
  const G = await linearForward(be, net.Wg, g, B);
  const Xw = new Float32Array(R * W * d);
  for (let r = 0; r < R; r++) {
    const b = Math.floor(r / L), i = r % L;
    for (let w = 0; w < W; w++) { const k = i + w - win; if (k < 0 || k >= L) continue; Xw.set(X.subarray((b * L + k) * d, (b * L + k + 1) * d), (r * W + w) * d); }
  }
  const preU = await linearForward(be, net.Wl, Xw, R);
  for (let r = 0; r < R; r++) { const b = Math.floor(r / L); for (let j = 0; j < D; j++) preU[r * D + j] += G[b * D + j]; }
  const U = relu(preU);
  const [pre2, QKV] = await Promise.all([linearForward(be, net.W2, U, R), linearForward(be, net.Wqkv, U, R)]), Hh = new Float32Array(R * D);
  const { P, O } = attend(QKV, B, L, net.cfg.A), Ao = await linearForward(be, net.Wa, O, R);
  for (let q = 0; q < Hh.length; q++) Hh[q] = U[q] + (pre2[q] > 0 ? pre2[q] : 0) + Ao[q];
  const logits = await linearForward(be, net.Wo, Hh, R);
  return { logits, cache: { ids, B, X, pre1, g, Xw, preU, U, pre2, Hh, QKV, P, O }, V };
}
// backward(be, net, cache, dlogits) — accumulates every gradient into the net
async function backward(be, net, cache, dlogits) {
  const { L, d, D, win } = net.cfg, W = 2 * win + 1, { ids, B, X, pre1, g, Xw, preU, U, pre2, Hh, QKV, P, O } = cache, R = B * L, A = net.cfg.A, W3 = 3 * A, sc = 1 / Math.sqrt(A);
  const dH = await back(be, net.Wo, Hh, dlogits, R);
  const dPre2 = new Float32Array(R * D); for (let q = 0; q < dPre2.length; q++) dPre2[q] = pre2[q] > 0 ? dH[q] : 0;
  const [dU, dO] = await Promise.all([back(be, net.W2, U, dPre2, R), back(be, net.Wa, O, dH, R)]);
  // back through the attention head: dO → dP and dV, then the softmax → dQ, dK (all into one [dq | dk | dv] row per cell)
  const dQKV = new Float32Array(R * W3), dP = new Float32Array(L);
  for (let b = 0; b < B; b++) for (let i = 0; i < L; i++) {
    const oi = (b * L + i) * A, qi = (b * L + i) * W3, pr = (b * L + i) * L; let dot = 0;
    for (let j = 0; j < L; j++) { const vj = (b * L + j) * W3 + 2 * A, p = P[pr + j]; let x = 0; for (let a = 0; a < A; a++) { x += dO[oi + a] * QKV[vj + a]; dQKV[vj + a] += p * dO[oi + a]; } dP[j] = x; dot += x * p; }
    for (let j = 0; j < L; j++) { const ds = P[pr + j] * (dP[j] - dot) * sc, kj = (b * L + j) * W3 + A; for (let a = 0; a < A; a++) { dQKV[qi + a] += ds * QKV[kj + a]; dQKV[kj + a] += ds * QKV[qi + a]; } }
  }
  const dx = await back(be, net.Wqkv, U, dQKV, R); for (let q = 0; q < dU.length; q++) dU[q] += dx[q];
  const dPreU = new Float32Array(R * D); for (let q = 0; q < dPreU.length; q++) dPreU[q] = preU[q] > 0 ? dU[q] + dH[q] : 0;
  const dG = new Float32Array(B * D); for (let r = 0; r < R; r++) { const b = Math.floor(r / L); for (let j = 0; j < D; j++) dG[b * D + j] += dPreU[r * D + j]; }
  const dXw = await back(be, net.Wl, Xw, dPreU, R);
  const dg = await back(be, net.Wg, g, dG, B);
  const dPre1 = new Float32Array(dg.length); for (let q = 0; q < dg.length; q++) dPre1[q] = pre1[q] > 0 ? dg[q] : 0;
  const dX = await back(be, net.W1, X, dPre1, B);
  for (let r = 0; r < R; r++) {
    const b = Math.floor(r / L), i = r % L;
    for (let w = 0; w < W; w++) { const k = i + w - win; if (k < 0 || k >= L) continue; const src = (r * W + w) * d, dst = (b * L + k) * d; for (let j = 0; j < d; j++) dX[dst + j] += dXw[src + j]; }
  }
  embedBackward(net.E, ids, dX, B, L);
  for (let r = 0; r < R; r++) { const p = (r % L) * d; for (let j = 0; j < d; j++) net.gP[p + j] += dX[r * d + j]; }
}

// weights as plain numbers, and back — the export bundle carries these
function save(net) { const out = { E: net.E.E, P: net.P }; for (const k of LAYERS) { out[k + 'W'] = net[k].W; out[k + 'b'] = net[k].b; } return { cfg: net.cfg, tensors: out }; }
function load(saved) {
  const net = make(saved.cfg), t = saved.tensors, put = (dst, src) => { if (!src || src.length !== dst.length) throw new Error('weights do not fit this network'); dst.set(src); };
  put(net.E.E, t.E); put(net.P, t.P);
  for (const k of LAYERS) { put(net[k].W, t[k + 'W']); put(net[k].b, t[k + 'b']); }
  return net;
}

// ---- the public boundary -------------------------------------------------------------------------------------------------
const cfgOk = (c) => !!c && [c.V, c.L].every((x) => Number.isInteger(x) && x > 0 && x <= 4096) && ['d', 'H', 'D', 'win', 'A'].every((k) => c[k] === undefined || (Number.isInteger(c[k]) && c[k] >= (k === 'win' ? 0 : 1) && c[k] <= 1024));
const netOk = (n) => !!n && typeof n === 'object' && cfgOk(n.cfg) && n.E && n.Wo && n.P instanceof Float32Array;
const fatal = (e) => { if (e && e.fatal === true) throw e; return null; };
export function makeDenoiser(cfg) { try { return cfgOk(cfg) ? make(cfg) : null; } catch { return null; } }
export function denoiserParams(net) { return netOk(net) ? params(net) : null; }
export async function denoiserForward(be, net, ids, B) {
  if (!netOk(net) || !be || typeof be.gemm !== 'function' || !Number.isInteger(B) || B < 1 || !ids || ids.length !== B * net.cfg.L) return null;
  for (let q = 0; q < ids.length; q++) if (!(ids[q] >= 0 && ids[q] <= net.cfg.V) || !Number.isInteger(ids[q])) return null;
  try { return await forward(be, net, ids, B); } catch (e) { return fatal(e); }
}
export async function denoiserBackward(be, net, cache, dlogits) {
  if (!netOk(net) || !cache || !dlogits || dlogits.length !== cache.B * net.cfg.L * net.cfg.V) return null;
  try { await backward(be, net, cache, dlogits); return true; } catch (e) { return fatal(e); }
}
export function saveDenoiser(net) { return netOk(net) ? save(net) : null; }
export function loadDenoiser(saved) { try { return saved && cfgOk(saved.cfg) && saved.tensors ? load(saved) : null; } catch { return null; } }
