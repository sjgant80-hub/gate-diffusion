// claims2.mjs — ROUND 2's claims, each a verdict worked out from the recorded run (data/run2.json) and nothing else. The
// bars are round 1's, unmoved (src/claims.mjs BARS); D1 and D4 keep their wording; D2 and D3 are measured on the real
// corpora, D2 on a quiet machine. A claim with no run behind it is PENDING (pass: null). Written and sealed before the run.
//   CLAIMS2               the claims, each with its bar in words and the test that rules on a run
//   verdicts2(run)        → [{ id, name, bar, pass, result }]
//   summary2(run)         → the pooled numbers the claims, the ablation and the page read
//   ablation2(run)        → the ablation rows: real corpus vs tiny pool (D3), GPU draw vs CPU draw (D2), round 1's frozen pool
//   receipts2(run)        → the page's receipts
// Pure and total.
import { BARS } from './claims.mjs';

const get = (o, k) => { try { return o == null ? undefined : o[k]; } catch { return undefined; } };
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const arr = (x) => (Array.isArray(x) ? x : []);
const sum = (xs) => xs.reduce((a, x) => a + (num(x) ? x : 0), 0);
const mean = (xs) => { const v = xs.filter(num); return v.length ? sum(v) / v.length : null; };
const pct = (x) => `${(100 * x).toFixed(1)}%`;
const ok = (u) => !!u && typeof u === 'object' && !get(u, 'error');
export { BARS };

// per preset: the timing sums, the regularity means, the novelty — for the real units and for the frozen round-1 units
function byPreset(units, withCpu) {
  const out = {};
  for (const p of units.filter(ok)) {
    const b = out[p.id] || (out[p.id] = { arMs: 0, dMs: 0, cMs: 0, arF: 0, dF: 0, rule: [], gate: [], data: [], novel: 0, n: 0, netValid: 0, netN: 0, hm: [], seeds: 0 });
    b.seeds++;
    b.arMs += get(get(p, 'autoregressive'), 'ms') || 0; b.dMs += get(get(p, 'diffusion'), 'ms') || 0; if (withCpu) b.cMs += get(get(p, 'diffusionCpu'), 'ms') || 0;
    b.arF += get(get(p, 'autoregressive'), 'forwards') || 0; b.dF += get(get(p, 'diffusion'), 'forwards') || 0;
    b.rule.push(get(get(p, 'diffusion'), 'rule')); b.gate.push(get(get(p, 'gateOnly'), 'rule')); b.data.push(get(p, 'heldOutRule') ?? get(p, 'dataRule'));
    b.novel += get(get(p, 'diffusion'), 'novel') || 0; b.n += get(get(p, 'diffusion'), 'n') || 0;
    b.netValid += get(get(p, 'networkOnly'), 'valid') || 0; b.netN += get(get(p, 'networkOnly'), 'n') || 0;
    const h = get(p, 'heldOut'); if (h && num(h.model) && h.uniform > 0) b.hm.push(h.model / h.uniform);
  }
  for (const b of Object.values(out)) {
    b.speedup = b.dMs > 0 ? b.arMs / b.dMs : null; b.speedupCpu = withCpu && b.cMs > 0 ? b.arMs / b.cMs : null;
    b.ruleModel = mean(b.rule); b.ruleGate = mean(b.gate); b.ruleData = mean(b.data); b.lift = num(b.ruleModel) && num(b.ruleGate) ? b.ruleModel - b.ruleGate : null;
    b.novelty = b.n ? b.novel / b.n : null; b.heldRatio = mean(b.hm);
  }
  return out;
}
const loads = (units) => units.filter(ok).map((u) => get(get(u, 'load'), 'before')).filter(num);

export function summary2(run) {
  const P = arr(get(run, 'presets')), T = arr(get(run, 'tiny')), S = arr(get(run, 'strangers')), F = arr(get(run, 'frozen'));
  const gated = [
    ...P.filter(ok).flatMap((p) => [get(p, 'diffusion'), get(p, 'diffusionCpu'), get(p, 'autoregressive'), get(p, 'gateOnly')]),
    ...T.filter(ok).flatMap((p) => [get(p, 'diffusion'), get(p, 'gateOnly')]),
    ...F.filter(ok).flatMap((p) => [get(p, 'diffusion'), get(p, 'autoregressive'), get(p, 'gateOnly')]),
    ...S.filter(ok).map((s) => get(s, 'diffusion')),
  ];
  const minted = sum(gated.map((g) => get(g, 'n'))), valid = sum(gated.map((g) => get(g, 'valid')));
  const real = byPreset(P, true), frozen = byPreset(F, false);
  const R = P.filter(ok), arMs = sum(R.map((p) => get(get(p, 'autoregressive'), 'ms'))), dMs = sum(R.map((p) => get(get(p, 'diffusion'), 'ms'))), cMs = sum(R.map((p) => get(get(p, 'diffusionCpu'), 'ms')));
  const novel = sum(R.map((p) => get(get(p, 'diffusion'), 'novel'))), dN = sum(R.map((p) => get(get(p, 'diffusion'), 'n')));
  const netN = sum(R.map((p) => get(get(p, 'networkOnly'), 'n'))), netValid = sum(R.map((p) => get(get(p, 'networkOnly'), 'valid')));
  const timed = loads(P), fallbacks = sum(R.map((p) => get(get(p, 'diffusion'), 'drawFallbacks')));
  return {
    presets: R.length, errors: [...P, ...T, ...S, ...F].filter((u) => !ok(u)).length, strangers: S.filter(ok).length,
    minted, valid, failures: minted - valid,
    speedup: dMs > 0 ? arMs / dMs : null, speedupCpu: cMs > 0 ? arMs / cMs : null, arMs, dMs, cMs,
    gpuDraw: R.length > 0 && R.every((p) => get(p, 'gpuDraw') === true && get(get(p, 'diffusion'), 'draw') === 'batch'), fallbacks,
    quiet: timed.length === R.length && timed.length > 0 && timed.every((x) => x <= get(get(run, 'protocol'), 'quietLoad')), maxLoad: timed.length ? Math.max(...timed) : null,
    novelty: dN ? novel / dN : null, netValidity: netN ? netValid / netN : null, byPreset: real, frozen,
  };
}
const whole = (run) => arr(get(run, 'presets')).length > 0;

export const CLAIMS2 = [
  { id: 'D1', name: 'Every minted structure passes the gate', bar: 'the independent judge accepts 100% of every structure the gated modes minted (diffusion with the GPU draw and with the CPU draw, left to right, the gate alone), on every preset, every seed, every stranger set and every ablation unit: 0 failures, and no unit errors',
    test: (run) => { const s = summary2(run); return { pass: s.minted > 0 && s.failures === 0 && s.errors === 0, result: `${s.valid} of ${s.minted} accepted · ${s.failures} failures${s.errors ? ` · ${s.errors} units in error` : ''}` }; } },
  { id: 'D2', name: 'Parallel diffusion is at least 4× faster than left-to-right', bar: `wall-clock to mint the same number of structures, pooled over the four real presets and three seeds: left-to-right ÷ 8-step diffusion with the lattice draw on the GPU ≥ ${BARS.speedup}× (same network, same gate, same device; left-to-right skips every forced cell free), measured on a quiet machine (CPU load sampled before each unit ≤ 35%)`,
    test: (run) => { const s = summary2(run); return { pass: num(s.speedup) && s.speedup >= BARS.speedup && s.gpuDraw && s.quiet, result: num(s.speedup) ? `${s.speedup.toFixed(2)}× pooled (GPU draw) · ${Object.entries(s.byPreset).map(([k, b]) => `${k} ${num(b.speedup) ? b.speedup.toFixed(1) : '?'}×`).join(' · ')} · CPU draw ${num(s.speedupCpu) ? s.speedupCpu.toFixed(2) : '?'}× · ${s.gpuDraw ? 'GPU draw on every unit' : 'GPU draw MISSING'} · load ≤ ${num(s.maxLoad) ? s.maxLoad : '?'}%${s.quiet ? '' : ' (NOT quiet)'}` : 'no timings' }; } },
  { id: 'D3', name: 'It generalises: new values, learned regularities', bar: `≥ ${pct(BARS.novelty)} of diffusion-minted structures, pooled over the four real presets, are not a copy of a training example, AND on every real preset the model follows the real data's regularities (src/real.mjs) at least ${BARS.ruleLift.toFixed(2)} more often than the gate alone (mean over seeds)`,
    test: (run) => { const s = summary2(run), rows = Object.entries(s.byPreset), lifted = rows.length === 4 && rows.every(([, b]) => num(b.lift) && b.lift >= BARS.ruleLift); return { pass: num(s.novelty) && s.novelty >= BARS.novelty && lifted, result: `novel ${num(s.novelty) ? pct(s.novelty) : '?'} · lift ${rows.map(([k, b]) => `${k} ${num(b.lift) ? (b.lift >= 0 ? '+' : '') + b.lift.toFixed(2) : '?'}`).join(' · ')}` }; } },
  { id: 'D4', name: 'A stranger\'s schema mints valid structures within 60 s of training', bar: `on each of the three round-2 stranger sets (real data, never run before the seal): training stops by ${BARS.strangerSeconds} s, 100% of minted structures pass the judge, and held-out loss is ≤ ${BARS.strangerRatio} × what the gate alone pays`,
    test: (run) => { const S = arr(get(run, 'strangers')); const good = (x) => ok(x) && get(get(x, 'train'), 'seconds') <= BARS.strangerSeconds + 1 && get(get(x, 'diffusion'), 'valid') === get(get(x, 'diffusion'), 'n') && get(get(x, 'diffusion'), 'n') > 0 && get(get(x, 'heldOut'), 'model') / get(get(x, 'heldOut'), 'uniform') <= BARS.strangerRatio; return { pass: S.length === 3 && S.every(good), result: S.length ? S.map((x) => (!ok(x) ? `${get(x, 'name')}: ${get(x, 'error')}` : `${get(x, 'name')} ${get(get(x, 'train'), 'seconds')} s, ${get(get(x, 'diffusion'), 'valid')}/${get(get(x, 'diffusion'), 'n')} valid, loss ×${(get(get(x, 'heldOut'), 'model') / get(get(x, 'heldOut'), 'uniform')).toFixed(2)}`)).join(' · ') : 'no stranger sets' }; } },
];

export function verdicts2(run) {
  return CLAIMS2.map((c) => {
    let r;
    try { r = whole(run) ? c.test(run) : { pass: null, result: 'the run has not been made' }; } catch { r = { pass: false, result: 'the record could not be read' }; }
    return { id: c.id, name: c.name, bar: c.bar, pass: r.pass, result: r.result };
  });
}

/** ablation2(run) → rows, one piece changed at a time: [{ piece, preset, a, b, what }] */
export function ablation2(run) {
  if (!whole(run)) return [];
  const s = summary2(run), T = arr(get(run, 'tiny')).filter(ok), rows = [];
  for (const [k, b] of Object.entries(s.byPreset)) {
    const t = T.find((x) => x.id === k);
    if (t) {
      const tl = num(get(get(t, 'diffusion'), 'rule')) && num(get(get(t, 'gateOnly'), 'rule')) ? t.diffusion.rule - t.gateOnly.rule : null;
      rows.push({ piece: 'corpus', preset: k, real: { lift: b.lift, novelty: b.novelty, heldRatio: b.heldRatio, trained: null }, tiny: { lift: tl, novelty: t.diffusion.n ? t.diffusion.novel / t.diffusion.n : null, heldRatio: t.heldOut.uniform > 0 ? t.heldOut.model / t.heldOut.uniform : null, trained: t.trained } });
    }
    rows.push({ piece: 'draw', preset: k, gpu: b.speedup, cpu: b.speedupCpu, dMs: b.dMs / Math.max(1, b.seeds), cMs: b.cMs / Math.max(1, b.seeds), arMs: b.arMs / Math.max(1, b.seeds), dF: b.dF / Math.max(1, b.seeds), arF: b.arF / Math.max(1, b.seeds) });
  }
  for (const [k, b] of Object.entries(s.frozen)) rows.push({ piece: 'frozen', preset: k, speedup: b.speedup, lift: b.lift, novelty: b.novelty });
  return rows;
}

export function receipts2(run) {
  if (!whole(run)) return [];
  const s = summary2(run), out = [];
  out.push({ was: num(s.netValidity) ? pct(s.netValidity) : '—', now: s.minted ? pct(s.valid / s.minted) : '—', label: `valid: the network alone, then with the gate (${s.minted} gated structures judged)` });
  if (num(s.speedup)) out.push({ was: num(s.speedupCpu) ? `${s.speedupCpu.toFixed(1)}×` : '1×', now: `${s.speedup.toFixed(1)}×`, label: 'faster than left to right: lattice draw on the CPU, then on the GPU' });
  const lifts = Object.values(s.byPreset).map((b) => b.lift).filter(num);
  if (lifts.length) out.push({ was: '+0.00', now: `+${Math.min(...lifts).toFixed(2)}`, label: 'regularities of real data the gate cannot know: the smallest lift over the gate alone' });
  if (num(s.novelty)) out.push({ was: '0%', now: pct(s.novelty), label: 'of minted structures new (not a training example)' });
  return out;
}

export default { CLAIMS2, BARS, verdicts2, receipts2, summary2, ablation2 };
