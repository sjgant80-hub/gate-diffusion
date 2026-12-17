// claims.mjs — this build's claims, each a verdict worked out from the recorded run and nothing else. A claim with
// no run behind it is PENDING (pass: null): never passed, never failed, by default. The bars are written here BEFORE the
// run and sealed (scripts/seal.mjs freezes this file).
//
//   CLAIMS                the claims, each with its bar in words and the test that rules on a run
//   verdicts(run)         → [{ id, name, bar, pass, result }]
//   receipts(run)         → the page's receipts: [{ was, now, label }], or [] while nothing is measured
//   summary(run)          → the pooled numbers the claims and the page both read
// Pure and total.
const get = (o, k) => { try { return o == null ? undefined : o[k]; } catch { return undefined; } };
const num = (x) => typeof x === 'number' && Number.isFinite(x);
const arr = (x) => (Array.isArray(x) ? x : []);
const sum = (xs) => xs.reduce((a, x) => a + (num(x) ? x : 0), 0);
const pct = (x) => `${(100 * x).toFixed(1)}%`;

export const BARS = Object.freeze({ speedup: 4, novelty: 0.9, ruleLift: 0.2, strangerSeconds: 60, strangerRatio: 0.75 });

// every structure the gated modes minted, and how many the independent judge accepted. (In D4 a zero baseline divides to
// Infinity or NaN and so fails the ratio bar.)
export function summary(run) {
  const P = arr(get(run, 'presets')).filter((p) => p && !get(p, 'error')), S = arr(get(run, 'strangers')).filter((s) => s && !get(s, 'error'));
  const gated = [...P.flatMap((p) => [get(p, 'diffusion'), get(p, 'autoregressive'), get(p, 'gateOnly')]), ...S.map((s) => get(s, 'diffusion'))];
  const minted = sum(gated.map((g) => get(g, 'n'))), valid = sum(gated.map((g) => get(g, 'valid')));
  const byPreset = {};
  for (const p of P) {
    const k = p.id, b = byPreset[k] || (byPreset[k] = { arMs: 0, dMs: 0, arF: 0, dF: 0, rule: [], gate: [], novel: 0, n: 0, netValid: 0, netN: 0 });
    b.arMs += get(get(p, 'autoregressive'), 'ms') || 0; b.dMs += get(get(p, 'diffusion'), 'ms') || 0;
    b.arF += get(get(p, 'autoregressive'), 'forwards') || 0; b.dF += get(get(p, 'diffusion'), 'forwards') || 0;
    b.rule.push(get(get(p, 'diffusion'), 'rule')); b.gate.push(get(get(p, 'gateOnly'), 'rule'));
    b.novel += get(get(p, 'diffusion'), 'novel') || 0; b.n += get(get(p, 'diffusion'), 'n') || 0;
    b.netValid += get(get(p, 'networkOnly'), 'valid') || 0; b.netN += get(get(p, 'networkOnly'), 'n') || 0;
  }
  const mean = (xs) => { const v = xs.filter(num); return v.length ? sum(v) / v.length : null; };
  for (const b of Object.values(byPreset)) { b.speedup = b.dMs > 0 ? b.arMs / b.dMs : null; b.ruleModel = mean(b.rule); b.ruleGate = mean(b.gate); b.lift = num(b.ruleModel) && num(b.ruleGate) ? b.ruleModel - b.ruleGate : null; }
  const arMs = sum(P.map((p) => get(get(p, 'autoregressive'), 'ms'))), dMs = sum(P.map((p) => get(get(p, 'diffusion'), 'ms')));
  const novel = sum(P.map((p) => get(get(p, 'diffusion'), 'novel'))), dN = sum(P.map((p) => get(get(p, 'diffusion'), 'n')));
  const netN = sum(P.map((p) => get(get(p, 'networkOnly'), 'n'))), netValid = sum(P.map((p) => get(get(p, 'networkOnly'), 'valid')));
  return { presets: P.length, strangers: S.length, minted, valid, failures: minted - valid, speedup: dMs > 0 ? arMs / dMs : null, arMs, dMs, novelty: dN ? novel / dN : null, netValidity: netN ? netValid / netN : null, byPreset };
}
const whole = (run) => arr(get(run, 'presets')).length > 0;

export const CLAIMS = [
  { id: 'D1', name: 'Every minted structure passes the gate', bar: 'the independent judge accepts 100% of every structure the gated modes minted, on every preset, every seed and every stranger set: 0 failures',
    test: (run) => { const s = summary(run); return { pass: s.minted > 0 && s.failures === 0 && arr(run.presets).every((p) => !get(p, 'error')) && arr(run.strangers).every((x) => !get(x, 'error')), result: `${s.valid} of ${s.minted} accepted · ${s.failures} failures` }; } },
  { id: 'D2', name: 'Parallel diffusion is at least 4× faster than left-to-right', bar: `wall-clock to mint the same number of valid structures, pooled over every preset and seed: left-to-right ÷ 8-step diffusion ≥ ${BARS.speedup}× (same network, same gate, same device; left-to-right skips every forced cell free)`,
    test: (run) => { const s = summary(run); return { pass: num(s.speedup) && s.speedup >= BARS.speedup, result: num(s.speedup) ? `${s.speedup.toFixed(2)}× pooled · ${Object.entries(s.byPreset).map(([k, b]) => `${k} ${num(b.speedup) ? b.speedup.toFixed(1) : '?'}×`).join(' · ')}` : 'no timings' }; } },
  { id: 'D3', name: 'It generalises: new values, learned regularities', bar: `≥ ${pct(BARS.novelty)} of diffusion-minted structures are not copies of a training example, AND on every preset the model follows the data's hidden regularities at least ${BARS.ruleLift.toFixed(2)} more often than the gate alone`,
    test: (run) => { const s = summary(run), rows = Object.entries(s.byPreset), lifted = rows.every(([, b]) => num(b.lift) && b.lift >= BARS.ruleLift); return { pass: num(s.novelty) && s.novelty >= BARS.novelty && rows.length > 0 && lifted, result: `novel ${num(s.novelty) ? pct(s.novelty) : '?'} · lift ${rows.map(([k, b]) => `${k} ${num(b.lift) ? (b.lift >= 0 ? '+' : '') + b.lift.toFixed(2) : '?'}`).join(' · ')}` }; } },
  { id: 'D4', name: 'A stranger\'s schema mints valid structures within 60 s of training', bar: `on each of the three stranger sets (never run before the seal): training stops by ${BARS.strangerSeconds} s, 100% of minted structures pass the judge, and held-out loss is ≤ ${BARS.strangerRatio} × what the gate alone pays`,
    test: (run) => { const S = arr(get(run, 'strangers')); const ok = (x) => !get(x, 'error') && get(get(x, 'train'), 'seconds') <= BARS.strangerSeconds + 1 && get(get(x, 'diffusion'), 'valid') === get(get(x, 'diffusion'), 'n') && get(get(x, 'diffusion'), 'n') > 0 && get(get(x, 'heldOut'), 'model') / get(get(x, 'heldOut'), 'uniform') <= BARS.strangerRatio; return { pass: S.length === 3 && S.every(ok), result: S.length ? S.map((x) => get(x, 'error') ? `${get(x, 'name')}: ${get(x, 'error')}` : `${get(x, 'name')} ${get(get(x, 'train'), 'seconds')} s, ${get(get(x, 'diffusion'), 'valid')}/${get(get(x, 'diffusion'), 'n')} valid, loss ×${(get(get(x, 'heldOut'), 'model') / get(get(x, 'heldOut'), 'uniform')).toFixed(2)}`).join(' · ') : 'no stranger sets' }; } },
];

export function verdicts(run) {
  return CLAIMS.map((c) => {
    let r;
    try { r = whole(run) ? c.test(run) : { pass: null, result: 'the run has not been made' }; } catch { r = { pass: false, result: 'the record could not be read' }; }
    return { id: c.id, name: c.name, bar: c.bar, pass: r.pass, result: r.result };
  });
}

export function receipts(run) {
  if (!whole(run)) return [];
  const s = summary(run), out = [];
  out.push({ was: num(s.netValidity) ? pct(s.netValidity) : '—', now: s.minted ? pct(s.valid / s.minted) : '—', label: `valid: the network alone, then with the gate (${s.minted} gated structures judged)` });
  if (num(s.speedup)) out.push({ was: '1×', now: `${s.speedup.toFixed(1)}×`, label: 'faster than the same model left to right, pooled' });
  if (num(s.novelty)) out.push({ was: '0%', now: pct(s.novelty), label: 'of minted structures new (not a training example)' });
  const st = arr(run.strangers).filter((x) => !get(x, 'error'));
  if (st.length) out.push({ was: `${Math.max(...st.map((x) => get(get(x, 'train'), 'seconds') || 0)).toFixed(0)} s`, now: `${sum(st.map((x) => get(get(x, 'diffusion'), 'valid')))}/${sum(st.map((x) => get(get(x, 'diffusion'), 'n')))}`, label: 'stranger schemas: longest training, then valid minted' });
  return out;
}

export default { CLAIMS, BARS, verdicts, receipts, summary };
