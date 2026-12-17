// gpu.mjs — the WebGPU backend for the training engine, forked from platonic-stitch's page/gpu.mjs. Only the matrix
// multiply runs on the GPU (the one primitive every layer, forward and backward, goes through); the gate, the losses, the
// optimiser and the data stay in the gated JS kernels. Same contract as nn.mjs's cpuBackend:
//   gemm(A, B, M, K, N, tA, tB) → Promise<Float32Array>
// The fork: platonic-stitch ran one thread per output with every read from global memory; this kernel stages 16×16 tiles of
// A and B in workgroup memory, so each value is read from global memory once per tile instead of once per product. Before
// it is trusted, it must agree with the CPU product on odd shapes in all four transpose modes.
import { gemmCPU } from '../vendor/stitch/nn.mjs';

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
  return be;
}
