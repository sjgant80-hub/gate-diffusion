// strangers.mjs — round 2's three stranger sets, written once before the seal from real data that no preset uses, each the
// way a stranger would bring it: 400 examples (300 to train on, the last 100 held out), in an order fixed by a hash.
//   healthcheck   compose healthcheck blocks, with a JSON Schema the stranger wrote
//   build         docker-compose build blocks (context, dockerfile, target), NO schema (the gate is read off the examples)
//   functions     the stranger's own small JavaScript functions (the ones outside the js preset's vocabulary), NO vocabulary
//   node scripts/corpus/strangers.mjs <raw folder>
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { canonicalFunction } from '../../src/jsfn.mjs';
import { canonical } from '../../src/schema.mjs';

const RAW = process.argv[2], OUT = 'data/stranger2', N = 400;
fs.mkdirSync(OUT, { recursive: true });
const lines = (f) => fs.readFileSync(path.join(RAW, f), 'utf8').split('\n').filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
const order = (xs) => [...new Set(xs)].map((t) => [createHash('sha256').update('stranger2:' + t).digest('hex'), t]).sort((a, b) => (a[0] < b[0] ? -1 : 1)).map(([, t]) => t);
const save = (name, kind, source, list, note) => { const ex = order(list).slice(0, N); if (ex.length < N) throw new Error(`${name}: only ${ex.length}`); fs.writeFileSync(path.join(OUT, `${name}.json`), JSON.stringify({ name, kind, source, note, examples: ex.join(kind === 'json' ? '\n' : '\n\n') }, null, 1) + '\n'); console.log(`${name}: ${ex.length} of ${new Set(list).size}`); };

// healthcheck: the stranger's schema
{
  const HC = { type: 'object', properties: {
    test: { type: 'array', items: { type: 'string', pattern: '^[A-Za-z0-9:/._-]{1,20}$' }, minItems: 2, maxItems: 4 },
    interval: { enum: ['5s', '10s', '15s', '30s', '60s', '1m', '1s', '2s', '3s', '20s'] },
    timeout: { enum: ['1s', '2s', '3s', '5s', '10s', '20s', '30s'] },
    retries: { type: 'integer', minimum: 1, maximum: 30 },
    start_period: { enum: ['5s', '10s', '15s', '20s', '30s', '40s', '60s'] },
  }, required: ['test'] };
  const out = [];
  for (const f of lines('compose.jsonl')) {
    const sv = f.data && f.data.services; if (!sv || typeof sv !== 'object') continue;
    for (const s of Object.values(sv)) {
      const h = s && s.healthcheck; if (!h || typeof h !== 'object' || !Array.isArray(h.test)) continue;
      const o = { test: h.test.map(String) };
      if (o.test.length < 2 || o.test.length > 4 || !o.test.every((x) => /^[A-Za-z0-9:/._-]{1,20}$/.test(x))) continue;
      let ok = true;
      for (const k of ['interval', 'timeout', 'start_period']) if (k in h) { if (HC.properties[k].enum.includes(String(h[k]))) o[k] = String(h[k]); else ok = false; }
      if ('retries' in h) { if (Number.isInteger(h.retries) && h.retries >= 1 && h.retries <= 30) o.retries = h.retries; else ok = false; }
      if (ok) out.push(canonical(HC, o));
    }
  }
  save('healthcheck', 'json', JSON.stringify(HC, null, 1), out, 'docker-compose healthcheck blocks (public GitHub repositories) whose test is 2–4 words; the schema is the stranger’s');
}
// build: no schema
{
  const out = [], ok = (v) => typeof v === 'string' && /^[A-Za-z0-9_./-]{1,24}$/.test(v);
  for (const f of lines('compose.jsonl')) {
    const sv = f.data && f.data.services; if (!sv || typeof sv !== 'object') continue;
    for (const s of Object.values(sv)) {
      const b = s && s.build; if (!b || typeof b !== 'object' || Array.isArray(b)) continue;
      const o = {}; let bad = false;
      for (const k of ['context', 'dockerfile', 'target']) if (k in b) { if (ok(b[k])) o[k] = b[k]; else bad = true; }
      if (!bad && Object.keys(o).length >= 2 && Object.keys(b).every((k) => ['context', 'dockerfile', 'target'].includes(k))) out.push(JSON.stringify(o));
    }
  }
  save('build', 'json', '', out, 'docker-compose build blocks (public GitHub repositories): context, dockerfile and target; no schema: the gate is read off the examples');
}
// functions: no vocabulary
{
  const inPreset = new Set(JSON.parse(fs.readFileSync('data/corpus/js.corpus.json', 'utf8')).train.concat(JSON.parse(fs.readFileSync('data/corpus/js.corpus.json', 'utf8')).heldOut));
  const out = lines('js.jsonl').map((r) => canonicalFunction(r.text)).filter((t) => t && !inPreset.has(t) && t.length <= 140);
  save('functions', 'jsfn', '', out, 'single-return JavaScript functions from npm packages (permissive licences) that are NOT in the js preset; no vocabulary: the gate reads it off the examples');
}
