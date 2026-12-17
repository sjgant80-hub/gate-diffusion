// gpu.mjs — the WebGPU backend: the training engine's gemm AND the lattice draw (see below), forked from platonic-stitch's page/gpu.mjs. Only the matrix
// multiply runs on the GPU (the one primitive every layer, forward and backward, goes through); the gate, the losses, the
// optimiser and the data stay in the gated JS kernels. Same contract as nn.mjs's cpuBackend:
//   gemm(A, B, M, K, N, tA, tB) → Promise<Float32Array>
// The fork: platonic-stitch ran one thread per output with every read from global memory; this kernel stages 16×16 tiles of
// A and B in workgroup memory, so each value is read from global memory once per tile instead of once per product. Before
// it is trusted, it must agree with the CPU product on odd shapes in all four transpose modes.
import { gemmCPU } from '../vendor/stitch/nn.mjs';
import { lit, seq, rep, oneOf, opt, compileGrammar, accepts } from '../src/grammar.mjs';
import { packMachine, scratchLayout, drawRef } from '../src/draw.mjs';

const WGSL = `
struct Dims { M: u32, K: u32, N: u32, tA: u32, tB: u32 };
@group(0) @binding(0) var<storage, read> A: array<f32>;
@group(0) @binding(1) var<storage, read> Bm: array<f32>;
@group(0) @binding(2) var<storage, read_write> C: array<f32>;
@group(0) @binding(3) var<uniform> d: Dims;
var<workgroup> As: array<array<f32, 16>, 16>;
var<workgroup> Bs: array<array<f32, 16>, 16>;
fn ga(r: u32, k: u32) -> f32 { if (r >= d.M || k >= d.K) { return 0.0; } if (d.tA == 1u) { return A[k * d.M + r]; } return A[r * d.K + k]; }
fn gb(k: u32, c: u32) -> f32 { if (k >= d.K || c >= d.N) { return 0.0; } if (d.tB == 1u) { return Bm[c * d.K + k]; } return Bm[k * d.N + c]; }
@compute @workgroup_size(16, 16)
fn main(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {
  let row = wid.y * 16u + lid.y; let col = wid.x * 16u + lid.x;
  var s: f32 = 0.0;
  let tiles = (d.K + 15u) / 16u;
  for (var t: u32 = 0u; t < tiles; t = t + 1u) {
    As[lid.y][lid.x] = ga(row, t * 16u + lid.x);
    Bs[lid.y][lid.x] = gb(t * 16u + lid.y, col);
    workgroupBarrier();
    for (var k: u32 = 0u; k < 16u; k = k + 1u) { s = s + As[lid.y][k] * Bs[k][lid.x]; }
    workgroupBarrier();
  }
  if (row < d.M && col < d.N) { C[row * d.N + col] = s; }
}`;
// ---- the lattice draw on the graphics chip ------------------------------------------------------------------------------
// src/draw.mjs's algorithm, phase for phase: one workgroup per grid, 256 threads over its states and cells. In: the packed
// machine (uploaded once), the committed cells and a seed per grid, the network's logits. Out: per cell the token, its share
// among the tokens the gate allows, how many the gate allows, and whether the network's favourite was forbidden.
const DRAW_WGSL = `
struct P { n: u32, L: u32, V: u32, S: u32, Wd: u32, nSets: u32, start: u32, Sw: u32,
  oFinal: u32, oGoff: u32, oGto: u32, oGset: u32, oGfrom: u32, oRgoff: u32, oRgrp: u32, oToff: u32,
  oTtok: u32, oTbits: u32, temp: f32, perW: u32, perSums: u32, perAlpha: u32, perBt: u32, perAb: u32,
  fW: u32, fSums: u32, fAlpha: u32, uBt: u32, uAb: u32, uEg: u32, uAm: u32, pad: u32 };
@group(0) @binding(0) var<storage, read> M: array<u32>;
@group(0) @binding(1) var<storage, read> CI: array<i32>;
@group(0) @binding(2) var<storage, read> LG: array<f32>;
@group(0) @binding(3) var<storage, read_write> F: array<f32>;
@group(0) @binding(4) var<storage, read_write> U: array<u32>;
@group(0) @binding(5) var<storage, read_write> O: array<u32>;
@group(0) @binding(6) var<uniform> p: P;
var<workgroup> red: array<f32, 256>;
var<workgroup> redi: array<u32, 256>;
var<workgroup> ab: array<atomic<u32>, 64>;
var<workgroup> flag: u32;
fn pcg(x: u32) -> u32 { let s = x * 747796405u + 2891336453u; let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u; return (w >> 22u) ^ w; }
fn unif(seed: u32, k: u32) -> f32 { return f32(pcg(seed ^ pcg(k)) >> 8u) / 16777216.0; }
// 8 lanes of 32 threads, one cell per lane: a lane's threads stride over the tokens, then a tree inside the lane
fn laneMax(tid: u32, lane: u32) { for (var h = 16u; h > 0u; h = h >> 1u) { if (lane < h) { let o = tid + h; if (red[o] > red[tid] || (red[o] == red[tid] && redi[o] < redi[tid])) { red[tid] = red[o]; redi[tid] = redi[o]; } } workgroupBarrier(); } }
fn laneSum(tid: u32, lane: u32) { for (var h = 16u; h > 0u; h = h >> 1u) { if (lane < h) { red[tid] = red[tid] + red[tid + h]; redi[tid] = redi[tid] + redi[tid + h]; } workgroupBarrier(); } }
fn has(g: u32, t: i32) -> bool { let k = M[p.oGset + g]; let tt = u32(t); return ((M[p.oTbits + k * p.Wd + (tt >> 5u)] >> (tt & 31u)) & 1u) == 1u; }
@compute @workgroup_size(256)
fn main(@builtin(local_invocation_index) tid: u32, @builtin(workgroup_id) wid: vec3<u32>) {
  let r = wid.x; let L = p.L; let V = p.V; let S = p.S; let Sw = p.Sw; let nS = p.nSets; let Wd = p.Wd;
  let wB = p.fW + r * p.perW; let sB = p.fSums + r * p.perSums; let aB = p.fAlpha + r * p.perAlpha;
  let btB = p.uBt + r * p.perBt; let abB = p.uAb + r * p.perAb; let egB = p.uEg + r * L; let amB = p.uAm + r * L;
  let cB = r * L; let lgB = r * L * V; let seed = u32(CI[p.n * L + r]);
  // A (8 cells at a time, 32 threads a cell): argmax of the logits, softmax at temperature, floored weights
  let lane = tid & 31u; let grp = tid >> 5u;
  for (var c0 = 0u; c0 < L; c0 = c0 + 8u) {
    let i = c0 + grp; let act = i < L; let lb = lgB + min(i, L - 1u) * V;
    var mx = -3.0e38; var am = 0u;
    if (act) { for (var t = lane; t < V; t = t + 32u) { let x = LG[lb + t]; if (x > mx) { mx = x; am = t; } } }
    red[tid] = mx; redi[tid] = am; workgroupBarrier(); laneMax(tid, lane);
    let mxs = red[grp * 32u] / p.temp; let amax = redi[grp * 32u];
    workgroupBarrier();
    let masked = act && CI[cB + min(i, L - 1u)] < 0;
    var s = 0.0;
    if (masked) { for (var t = lane; t < V; t = t + 32u) { let e = exp(LG[lb + t] / p.temp - mxs); F[wB + i * V + t] = e; s = s + e; } }
    red[tid] = s; redi[tid] = 0u; workgroupBarrier(); laneSum(tid, lane);
    let tot = red[grp * 32u];
    if (masked) { for (var t = lane; t < V; t = t + 32u) { F[wB + i * V + t] = max(F[wB + i * V + t] / tot, 1e-12); } }
    if (act && lane == 0u) { U[amB + i] = amax; }
    workgroupBarrier();
  }
  storageBarrier(); workgroupBarrier();
  // B
  for (var q = tid; q < L * nS; q = q + 256u) {
    let i = q / nS; let k = q % nS;
    if (CI[cB + i] < 0) { var x = 0.0; for (var z = M[p.oToff + k]; z < M[p.oToff + k + 1u]; z = z + 1u) { x = x + F[wB + i * V + M[p.oTtok + z]]; } F[sB + i * nS + k] = x; }
  }
  storageBarrier(); workgroupBarrier();
  // C
  for (var wi = tid; wi < Sw; wi = wi + 256u) {
    var word = 0u; for (var b = 0u; b < 32u; b = b + 1u) { let s = wi * 32u + b; if (s < S && M[p.oFinal + s] != 0u) { word = word | (1u << b); } }
    U[btB + L * Sw + wi] = word;
  }
  storageBarrier(); workgroupBarrier();
  for (var ii = 0u; ii < L; ii = ii + 1u) {
    let i = L - 1u - ii; let c = CI[cB + i];
    for (var wi = tid; wi < Sw; wi = wi + 256u) {
      var word = 0u;
      for (var b = 0u; b < 32u; b = b + 1u) {
        let s = wi * 32u + b; if (s >= S) { break; }
        for (var g = M[p.oGoff + s]; g < M[p.oGoff + s + 1u]; g = g + 1u) {
          let v = M[p.oGto + g];
          if ((c < 0 || has(g, c)) && ((U[btB + (i + 1u) * Sw + (v >> 5u)] >> (v & 31u)) & 1u) == 1u) { word = word | (1u << b); break; }
        }
      }
      U[btB + i * Sw + wi] = word;
    }
    storageBarrier(); workgroupBarrier();
  }
  if (tid == 0u) { flag = (U[btB + (p.start >> 5u)] >> (p.start & 31u)) & 1u; }
  let ok = workgroupUniformLoad(&flag);
  if (ok == 0u) { for (var i = tid; i < L; i = i + 256u) { O[(r * L + i) * 4u] = 0xffffffffu; } return; }
  // D
  for (var s = tid; s < S; s = s + 256u) { F[aB + s] = select(0.0, 1.0, s == p.start); }
  storageBarrier(); workgroupBarrier();
  for (var i = 0u; i < L; i = i + 1u) {
    let c = CI[cB + i];
    if (tid < 64u) { atomicStore(&ab[tid], 0u); }
    workgroupBarrier();
    var acc: array<u32, 64>; for (var q = 0u; q < Wd; q = q + 1u) { acc[q] = 0u; }
    var sum = 0.0;
    for (var v = tid; v < S; v = v + 256u) {
      var a = 0.0;
      if (((U[btB + (i + 1u) * Sw + (v >> 5u)] >> (v & 31u)) & 1u) == 1u) {
        for (var k = M[p.oRgoff + v]; k < M[p.oRgoff + v + 1u]; k = k + 1u) {
          let g = M[p.oRgrp + k]; let u = M[p.oGfrom + g]; let au = F[aB + i * S + u];
          if (!(au > 0.0) || ((U[btB + i * Sw + (u >> 5u)] >> (u & 31u)) & 1u) == 0u || (c >= 0 && !has(g, c))) { continue; }
          if (c >= 0) { a = a + au; acc[u32(c) >> 5u] = acc[u32(c) >> 5u] | (1u << (u32(c) & 31u)); }
          else { let k2 = M[p.oGset + g]; a = a + au * F[sB + i * nS + k2]; for (var q = 0u; q < Wd; q = q + 1u) { acc[q] = acc[q] | M[p.oTbits + k2 * Wd + q]; } }
        }
      }
      F[aB + (i + 1u) * S + v] = a; sum = sum + a;
    }
    for (var q = 0u; q < Wd; q = q + 1u) { if (acc[q] != 0u) { atomicOr(&ab[q], acc[q]); } }
    red[tid] = sum;
    workgroupBarrier();
    for (var h = 128u; h > 0u; h = h >> 1u) { if (tid < h) { red[tid] = red[tid] + red[tid + h]; } workgroupBarrier(); }
    let tot = red[0];
    for (var v = tid; v < S; v = v + 256u) { F[aB + (i + 1u) * S + v] = F[aB + (i + 1u) * S + v] / tot; }
    if (tid < Wd) { U[abB + i * Wd + tid] = atomicLoad(&ab[tid]); }
    storageBarrier(); workgroupBarrier();
  }
  // E1
  if (tid == 0u) {
    var tot = 0.0; var last = 0u;
    for (var v = 0u; v < S; v = v + 1u) { let a = F[aB + L * S + v]; if (M[p.oFinal + v] != 0u && a > 0.0) { tot = tot + a; last = v; } }
    var x = unif(seed, 0x7fffffu) * tot; var cur = last;
    for (var v = 0u; v < S; v = v + 1u) { let a = F[aB + L * S + v]; if (M[p.oFinal + v] != 0u && a > 0.0) { x = x - a; if (x <= 0.0) { cur = v; break; } } }
    for (var ii = 0u; ii < L; ii = ii + 1u) {
      let i = L - 1u - ii; let c = CI[cB + i]; var t2 = 0.0; var lastg = 0u;
      for (var k = M[p.oRgoff + cur]; k < M[p.oRgoff + cur + 1u]; k = k + 1u) {
        let g = M[p.oRgrp + k]; let au = F[aB + i * S + M[p.oGfrom + g]];
        if ((c < 0 || has(g, c)) && au > 0.0) { var gw = 1.0; if (c < 0) { gw = F[sB + i * nS + M[p.oGset + g]]; } t2 = t2 + au * gw; lastg = g; }
      }
      var y = unif(seed, 2u * i + 1u) * t2; var pickg = lastg;
      for (var k = M[p.oRgoff + cur]; k < M[p.oRgoff + cur + 1u]; k = k + 1u) {
        let g = M[p.oRgrp + k]; let au = F[aB + i * S + M[p.oGfrom + g]];
        if ((c < 0 || has(g, c)) && au > 0.0) { var gw = 1.0; if (c < 0) { gw = F[sB + i * nS + M[p.oGset + g]]; } y = y - au * gw; if (y <= 0.0) { pickg = g; break; } }
      }
      U[egB + i] = pickg; cur = M[p.oGfrom + pickg];
    }
  }
  storageBarrier(); workgroupBarrier();
  // E2: every cell's token within its edge's set (one thread a cell)
  for (var i = tid; i < L; i = i + 256u) {
    let c = CI[cB + i]; let st = M[p.oGset + U[egB + i]]; let z0 = M[p.oToff + st]; let z1 = M[p.oToff + st + 1u];
    var tok = u32(max(c, 0));
    if (c < 0) {
      var tw = 0.0; for (var z = z0; z < z1; z = z + 1u) { tw = tw + F[wB + i * V + M[p.oTtok + z]]; }
      var y = unif(seed, 2u * i + 2u) * tw; tok = M[p.oTtok + z1 - 1u];
      for (var z = z0; z < z1; z = z + 1u) { y = y - F[wB + i * V + M[p.oTtok + z]]; if (y <= 0.0) { tok = M[p.oTtok + z]; break; } }
    }
    O[(r * L + i) * 4u] = tok;
  }
  storageBarrier(); workgroupBarrier();
  // F (8 cells at a time, 32 threads a cell): how many tokens the gate allows, the chosen token's share among them, and
  // whether the network's favourite was one the gate forbids
  for (var c0 = 0u; c0 < L; c0 = c0 + 8u) {
    let i = c0 + grp; let act = i < L; let ii = min(i, L - 1u); let lb = lgB + ii * V; let ab0 = abB + ii * Wd;
    var mx = -3.0e38; var ch = 0u;
    if (act) {
      for (var q = lane; q < Wd; q = q + 32u) { ch = ch + countOneBits(U[ab0 + q]); }
      for (var t = lane; t < V; t = t + 32u) { if (((U[ab0 + (t >> 5u)] >> (t & 31u)) & 1u) == 1u) { mx = max(mx, LG[lb + t] / p.temp); } }
    }
    red[tid] = mx; redi[tid] = 0u; workgroupBarrier(); laneMax(tid, lane);
    let mxa = red[grp * 32u];
    workgroupBarrier();
    var s = 0.0;
    if (act) { for (var t = lane; t < V; t = t + 32u) { if (((U[ab0 + (t >> 5u)] >> (t & 31u)) & 1u) == 1u) { s = s + exp(LG[lb + t] / p.temp - mxa); } } }
    red[tid] = s; redi[tid] = ch; workgroupBarrier(); laneSum(tid, lane);
    if (act && lane == 0u) {
      let tot = red[grp * 32u]; let chs = redi[grp * 32u]; let o = (r * L + i) * 4u; let tok = O[o];
      let am = U[amB + i]; let bad = select(1u, 0u, ((U[ab0 + (am >> 5u)] >> (am & 31u)) & 1u) == 1u);
      var conf = 1.0; if (chs != 1u) { conf = exp(LG[lb + tok] / p.temp - mxa) / tot; }
      O[o + 1u] = bitcast<u32>(conf); O[o + 2u] = chs; O[o + 3u] = bad;
    }
    workgroupBarrier();
  }
}`;
// attachDraw(be) → be.draw(m, commits, logits, temp, seeds), the same contract as drawRef, or nothing when the graphics chip
// does not reproduce the reference draw on a test machine (the CPU draw is used then, and be.drawCheck says why)
async function attachDraw(be) {
  const device = be.device, U = GPUBufferUsage;
  if (!device || device.limits.maxStorageBuffersPerShaderStage < 6) { be.drawCheck = { ok: false, why: 'too few storage buffers' }; return; }
  const module = device.createShaderModule({ code: DRAW_WGSL });
  const info = module.getCompilationInfo ? await module.getCompilationInfo() : null;
  if (info && info.messages.some((x) => x.type === 'error')) { be.drawCheck = { ok: false, why: 'shader: ' + info.messages.filter((x) => x.type === 'error').map((x) => `${x.lineNum}:${x.linePos} ${x.message}`).join('; ') }; return; }
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const packed = new WeakMap(), LIMIT = Math.min(device.limits.maxStorageBufferBindingSize, 256 * 2 ** 20);
  const buf = (bytes, usage) => device.createBuffer({ size: Math.max(256, Math.ceil(bytes / 256) * 256), usage });
  const machineBuf = (m) => {
    let x = packed.get(m); if (x) return x;
    const pk = packMachine(m), b = buf(pk.u32.byteLength, U.STORAGE | U.COPY_DST); device.queue.writeBuffer(b, 0, pk.u32);
    x = { b, o: pk.o }; packed.set(m, x); return x;
  };
  async function drawChunk(m, commits, logits, temp, seeds) {
    const n = commits.length, { L, V } = m, mb = machineBuf(m), o = mb.o, lay = scratchLayout(m, n);
    if (m.Wd > 64) return null;
    const ci = new Int32Array(n * L + n); commits.forEach((c, r) => ci.set(c, r * L)); seeds.forEach((s, r) => { ci[n * L + r] = s | 0; });
    const P = new Uint32Array(32), Pf = new Float32Array(P.buffer);
    P.set([n, L, V, o.S, o.Wd, o.nSets, o.start, o.Sw, o.final, o.goff, o.gto, o.gset, o.gfrom, o.rgoff, o.rgrp, o.toff, o.ttok, o.tbits]);
    Pf[18] = temp; P.set([lay.per.w, lay.per.sums, lay.per.alpha, lay.per.bt, lay.per.abits, lay.f.w, lay.f.sums, lay.f.alpha, lay.u.bt, lay.u.abits, lay.u.egrp, lay.u.amax, 0], 19);
    const bCI = buf(ci.byteLength, U.STORAGE | U.COPY_DST), bLG = buf(logits.byteLength, U.STORAGE | U.COPY_DST), bF = buf(4 * lay.f.total, U.STORAGE), bU = buf(4 * lay.u.total, U.STORAGE), bO = buf(16 * n * L, U.STORAGE | U.COPY_SRC), bR = buf(16 * n * L, U.MAP_READ | U.COPY_DST), bP = buf(128, U.UNIFORM | U.COPY_DST);
    device.queue.writeBuffer(bCI, 0, ci); device.queue.writeBuffer(bLG, 0, logits); device.queue.writeBuffer(bP, 0, P);
    const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [mb.b, bCI, bLG, bF, bU, bO, bP].map((b, i) => ({ binding: i, resource: { buffer: b } })) });
    const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
    pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(n); pass.end();
    enc.copyBufferToBuffer(bO, 0, bR, 0, 16 * n * L); device.queue.submit([enc.finish()]);
    await bR.mapAsync(GPUMapMode.READ, 0, 16 * n * L);
    const raw = new Uint32Array(bR.getMappedRange(0, 16 * n * L).slice(0)), f = new Float32Array(raw.buffer); bR.unmap();
    for (const b of [bCI, bLG, bF, bU, bO, bR, bP]) b.destroy();
    return commits.map((_, r) => {
      if (raw[r * L * 4] === 0xffffffff) return null;
      const grid = new Int32Array(L), conf = new Float32Array(L), choices = new Uint32Array(L), bad = new Uint8Array(L);
      for (let i = 0; i < L; i++) { const q = (r * L + i) * 4; grid[i] = raw[q]; conf[i] = f[q + 1]; choices[i] = raw[q + 2]; bad[i] = raw[q + 3]; }
      return { grid, conf, choices, bad };
    });
  }
  const draw = async (m, commits, logits, temp, seeds) => {
    const L = m.L, V = m.V, per = scratchLayout(m, 1).bytes + 4 * L * V + 16 * L, step = Math.max(1, Math.floor(LIMIT / per)), out = [];
    for (let k = 0; k < commits.length; k += step) {
      const part = await drawChunk(m, commits.slice(k, k + step), logits.subarray(k * L * V, Math.min(commits.length, k + step) * L * V), temp, seeds.slice(k, k + step));
      if (!part) return null; out.push(...part);
    }
    return out;
  };
  // the check: on a test grammar, the GPU must draw only valid grids and agree with the reference draw almost always (the
  // two differ only where float32 and float64 round a running sum across a sampling threshold differently)
  const g = compileGrammar(seq([lit('{'), rep(seq([oneOf(['a', 'bb', 'c']), opt(oneOf(['1', '2']))]), 1, 5, ','), lit('}')])).machine;
  let s = 99; const rnd = () => { s = (Math.imul(s, 1103515245) + 12345) >>> 0; return s / 4294967296; };
  const N = 48, commits = Array.from({ length: N }, (_, r) => Int32Array.from({ length: g.L }, (_, i) => (r % 3 === 0 && i === 0 ? 1 : -1)));
  const logits = Float32Array.from({ length: N * g.L * g.V }, () => (rnd() - 0.5) * 6), seeds = Array.from({ length: N }, (_, r) => 1000 + r * 7);
  try {
    const got = await draw(g, commits, logits, 0.7, seeds), want = drawRef(g, commits, logits, 0.7, seeds);
    const valid = got && got.every((x) => x && accepts(g, x.grid)), same = got ? got.filter((x, r) => x && want[r] && x.grid.every((t, i) => t === want[r].grid[i])).length : 0;
    if (!valid || same < 0.9 * N) { be.drawCheck = { ok: false, why: `test grammar: ${valid ? 'valid' : 'INVALID grids'}, ${same}/${N} agree with the reference` }; return; }
    be.drawCheck = { ok: true, agree: `${same}/${N}` }; be.draw = draw;
  } catch (e) { be.drawCheck = { ok: false, why: String(e && e.message || e) }; }
}
export async function makeGpuBackend() {
  if (typeof navigator === 'undefined' || !navigator.gpu) return null;
  const adapter = await navigator.gpu.requestAdapter(); if (!adapter) return null;
  const device = await adapter.requestDevice();
  const module = device.createShaderModule({ code: WGSL });
  const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
  const U = GPUBufferUsage, pool = new Map(), CAP = 192 * 2 ** 20;
  let pooled = 0;
  // buffers are pooled by (usage, rounded size): a training step repeats the same few shapes thousands of times. The pool
  // is capped: past CAP bytes a returned buffer is destroyed, and trim() empties it (a long run meets many shapes, and a
  // mapped read-back buffer holds memory on both sides until it is destroyed).
  const take = (bytes, usage) => { const size = Math.max(256, Math.ceil(bytes / 256) * 256), k = usage + ':' + size, l = pool.get(k); if (l && l.length) { pooled -= size; return { size, k, buf: l.pop() }; } return { size, k, buf: device.createBuffer({ size, usage }) }; };
  const give = (h) => { if (pooled + h.size > CAP) { h.buf.destroy(); return; } if (!pool.has(h.k)) pool.set(h.k, []); pool.get(h.k).push(h.buf); pooled += h.size; };
  const dimsArr = new Uint32Array(8);
  const be = {
    name: 'webgpu',
    async gemm(A, B, M, K, N, tA = false, tB = false) {
      const bytes = M * N * 4;
      const hA = take(A.byteLength, U.STORAGE | U.COPY_DST), hB = take(B.byteLength, U.STORAGE | U.COPY_DST), hC = take(bytes, U.STORAGE | U.COPY_SRC), hR = take(bytes, U.MAP_READ | U.COPY_DST), hD = take(32, U.UNIFORM | U.COPY_DST);
      device.queue.writeBuffer(hA.buf, 0, A); device.queue.writeBuffer(hB.buf, 0, B);
      dimsArr.set([M, K, N, tA ? 1 : 0, tB ? 1 : 0, 0, 0, 0]); device.queue.writeBuffer(hD.buf, 0, dimsArr);
      const bind = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: hA.buf } }, { binding: 1, resource: { buffer: hB.buf } }, { binding: 2, resource: { buffer: hC.buf } }, { binding: 3, resource: { buffer: hD.buf } }] });
      const enc = device.createCommandEncoder(), pass = enc.beginComputePass();
      pass.setPipeline(pipeline); pass.setBindGroup(0, bind); pass.dispatchWorkgroups(Math.ceil(N / 16), Math.ceil(M / 16)); pass.end();
      enc.copyBufferToBuffer(hC.buf, 0, hR.buf, 0, bytes); device.queue.submit([enc.finish()]);
      await hR.buf.mapAsync(GPUMapMode.READ, 0, bytes);
      const out = new Float32Array(hR.buf.getMappedRange(0, bytes).slice(0)); hR.buf.unmap();
      for (const h of [hA, hB, hC, hR, hD]) give(h);
      return out;
    },
    device,
    trim() { for (const l of pool.values()) for (const b of l) b.destroy(); pool.clear(); pooled = 0; },
    get pooledBytes() { return pooled; },
  };
  // a failing GPU is fatal to a run: the kernels return null on malformed input but let an error marked fatal through
  const rawGemm = be.gemm; be.gemm = async (...args) => { try { return await rawGemm.apply(be, args); } catch (e) { if (e && typeof e === 'object') e.fatal = true; throw e; } };
  // self-test: the GPU must agree with the CPU product, on shapes that are not multiples of the tile, in every transpose mode
  let seed = 7; const rnd = () => { seed = (seed * 1103515245 + 12345) >>> 0; return (seed / 4294967296) - 0.5; };
  const M = 37, K = 29, N = 41, A = Float32Array.from({ length: M * K }, rnd), B = Float32Array.from({ length: K * N }, rnd);
  for (const [tA, tB] of [[false, false], [true, false], [false, true], [true, true]]) {
    const g = await be.gemm(A, B, M, K, N, tA, tB), c = gemmCPU(A, B, M, K, N, tA, tB);
    for (let i = 0; i < c.length; i++) if (Math.abs(g[i] - c[i]) > 1e-4 * (1 + Math.abs(c[i]))) return null;
  }
  await attachDraw(be);
  return be;
}
