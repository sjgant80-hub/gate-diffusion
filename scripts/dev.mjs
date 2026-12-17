// dev.mjs — development probe on DEV seeds only (never the sealed seeds): grammar sizes, a short training, one sampling.
import { PRESETS, examples, joinExamples, ruleRate } from '../src/presets.mjs';
import { buildSpec } from '../src/schema.mjs';
import { detokenize } from '../src/grammar.mjs';
import { judge } from '../src/judge.mjs';
import { makeDenoiser } from '../src/denoiser.mjs';
import { train, diffuseGrids, autoregressive, heldOut } from '../src/diffuse.mjs';
import { cpuBackend } from '../vendor/stitch/nn.mjs';
const ids = process.argv[2] ? process.argv[2].split(',') : Object.keys(PRESETS);
const steps = +(process.argv[3] || 0), N = +(process.argv[4] || 16);
for (const id of ids) {
  const p = PRESETS[id];
  const ex = examples(id, 600, 9001);
  const b = buildSpec({ kind: p.kind, source: p.source, examples: joinExamples(id, ex), oracle: p.oracle, lang: p.lang });
  if (b.error) { console.log(id, 'ERROR', b.error); continue; }
  const m = b.machine;
  const bad = b.texts.filter((t) => judge(b.spec, t).verdict !== 'ACCEPT');
  console.log(`${id}: L=${m.L} S=${m.S} E=${m.E} V=${m.V} examples ${b.grids.length} rejected ${b.rejected.length} judge-rejects-data ${bad.length} dataRule=${ruleRate(id, b.texts).toFixed(3)}`);
  if (bad.length) console.log(bad[0], judge(b.spec, bad[0]));
  if (!steps) continue;
  const net = makeDenoiser({ V: m.V, L: m.L, seed: 1 });
  const tr = b.grids.slice(0, 500), ho = b.grids.slice(500);
  let t = Date.now();
  const r = await train(cpuBackend, net, m, tr, { steps, batch: 32, seed: 2, onStep: (s, l) => { if (s % 50 === 0) console.log('  step', s, l.toFixed(3), ((Date.now() - t) / s).toFixed(0) + 'ms/step'); } });
  const h = await heldOut(cpuBackend, net, m, ho, { seed: 3 });
  console.log(`  trained ${r.steps} in ${r.seconds.toFixed(1)}s heldout model ${h.model.toFixed(3)} uniform ${h.uniform.toFixed(3)} ratio ${(h.model / h.uniform).toFixed(3)}`);
  t = Date.now(); const d = await diffuseGrids(cpuBackend, net, m, N, { seed: 4 }); const td = Date.now() - t;
  t = Date.now(); const a = await autoregressive(cpuBackend, net, m, N, { seed: 5 }); const ta = Date.now() - t;
  const u = await diffuseGrids(cpuBackend, null, m, N, { seed: 6 });
  const ug = await diffuseGrids(cpuBackend, net, m, N, { seed: 7, gate: false });
  const txt = (g) => g.grids.map((x) => detokenize(m, x));
  const dv = txt(d), av = txt(a), uv = txt(u), gv = txt(ug);
  const ok = (l) => l.filter((x) => judge(b.spec, x).verdict === 'ACCEPT').length;
  const seen = new Set(b.texts.slice(0, 500));
  console.log(`  diffuse ${td}ms fwd ${d.stats.forwards} valid ${ok(dv)}/${N} novel ${dv.filter((x) => !seen.has(x)).length} rule ${ruleRate(id, dv)?.toFixed(3)} stats ${JSON.stringify(d.stats)}`);
  console.log(`  AR      ${ta}ms fwd ${a.stats.forwards} valid ${ok(av)}/${N} rule ${ruleRate(id, av)?.toFixed(3)}  speedup ${(ta / td).toFixed(2)}x`);
  console.log(`  gate-only rule ${ruleRate(id, uv)?.toFixed(3)} valid ${ok(uv)}/${N} · ungated valid ${ok(gv)}/${N}`);
  console.log('  sample:', dv[0].replace(/\n/g, '⏎'));
  console.log('  sample:', dv[1].replace(/\n/g, '⏎'));
}
