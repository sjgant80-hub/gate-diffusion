// build.mjs — the REAL CORPUS for round 2. Reads what the fetchers and the extractor wrote (raw folder, outside the repo),
// projects each real record onto the preset's schema (the fields the gate covers, with their real values), drops exact
// duplicates, and splits it ONCE by a hash of the canonical text: about one in five records goes to the held-out set, which
// no network ever trains on. The schema each preset's gate compiles is written from the whole projected corpus (it is the
// specification of the format, like an enum of the licences that occur); src/presets.mjs reads it from data/corpus/.
//   node scripts/corpus/build.mjs <raw folder>
// Writes data/corpus/<preset>.corpus.json: { preset, source, schema (or vocabulary), train: [...], heldOut: [...], counts, sources }.
import fs from 'node:fs';
import path from 'node:path';
import { createHash } from 'node:crypto';
import { canonicalFunction, functionWords } from '../../src/jsfn.mjs';
import { canonical } from '../../src/schema.mjs';

const RAW = process.argv[2];
const OUT = 'data/corpus';
fs.mkdirSync(OUT, { recursive: true });
const lines = (f) => fs.readFileSync(path.join(RAW, f), 'utf8').split('\n').filter(Boolean).map((l) => { try { return JSON.parse(l); } catch { return null; } }).filter(Boolean);
const top = (vals, k, min = 2) => { const c = new Map(); for (const v of vals) if (v !== undefined && v !== null) c.set(v, (c.get(v) || 0) + 1); return [...c].filter(([, n]) => n >= min).sort((a, b) => b[1] - a[1] || String(a[0]).localeCompare(String(b[0]))).slice(0, k).map(([v]) => v); };
const heldOutOf = (text) => parseInt(createHash('sha256').update(text).digest('hex').slice(0, 8), 16) % 5 === 0;
function write(preset, source, schema, records, sources, note) {
  const seen = new Set(), train = [], heldOut = [];
  for (const r of records) { if (seen.has(r.text)) continue; seen.add(r.text); (heldOutOf(r.text) ? heldOut : train).push(r.text); }
  const doc = { v: 'gate-diffusion-corpus/1', preset, source, note, schema, counts: { records: records.length, distinct: seen.size, train: train.length, heldOut: heldOut.length }, train, heldOut, sources };
  fs.writeFileSync(path.join(OUT, `${preset}.corpus.json`), JSON.stringify(doc) + '\n');
  console.log(`${preset}: ${records.length} projected, ${seen.size} distinct → train ${train.length}, held out ${heldOut.length}`);
}

// ---- npm package.json -----------------------------------------------------------------------------------------------------
{
  const all = lines('npm/manifests.jsonl');
  const DEV = ['typescript', 'mocha', 'vitest', 'tape', 'jest', 'tap'];
  const okName = (n) => /^[a-z][a-z0-9-]{1,19}$/.test(n), okVer = (v) => /^[0-9]{1,2}\.[0-9]{1,2}\.[0-9]{1,2}$/.test(v), DEV_FORMS = ['^\\^[0-9]{1,2}\\.[0-9]{1,2}\\.[0-9]{1,2}$', '^~[0-9]{1,2}\\.[0-9]{1,2}\\.[0-9]{1,2}$', '^[0-9]{1,2}\\.[0-9]{1,2}\\.[0-9]{1,2}$', '^\\^[0-9]{1,2}\\.[0-9]{1,2}$', '^\\^[0-9]{1,2}$'], okDev = (v) => typeof v === 'string' && DEV_FORMS.some((f) => new RegExp(f).test(v));
  const base = all.filter((m) => okName(m.name) && okVer(m.version));
  const LIC = top(base.map((m) => m.license).filter((x) => typeof x === 'string'), 8), MAIN = top(base.map((m) => m.main).filter((x) => typeof x === 'string' && x), 12);
  const TYPES = top(base.map((m) => m.types || m.typings).filter((x) => typeof x === 'string'), 12), TEST = top(base.map((m) => m.scripts && m.scripts.test).filter((x) => typeof x === 'string' && x.length <= 40), 14);
  const schema = { type: 'object', properties: {
    name: { type: 'string', pattern: '^[a-z][a-z0-9-]{1,19}$' },
    version: { type: 'string', pattern: '^[0-9]{1,2}\\.[0-9]{1,2}\\.[0-9]{1,2}$' },
    license: { enum: LIC }, type: { enum: ['module', 'commonjs'] }, main: { enum: MAIN }, types: { enum: TYPES },
    scripts: { type: 'object', properties: { test: { enum: TEST } }, required: ['test'] },
    devDependencies: { type: 'object', properties: Object.fromEntries(DEV.map((d) => [d, { anyOf: DEV_FORMS.map((f) => ({ type: 'string', pattern: f })) }])) },
  }, required: ['name', 'version'] };
  const recs = base.map((m) => {
    const o = { name: m.name, version: m.version };
    if (LIC.includes(m.license)) o.license = m.license;
    if (m.type === 'module' || m.type === 'commonjs') o.type = m.type;
    if (MAIN.includes(m.main)) o.main = m.main;
    const ty = m.types || m.typings; if (TYPES.includes(ty)) o.types = ty;
    if (m.scripts && TEST.includes(m.scripts.test)) o.scripts = { test: m.scripts.test };
    const dv = {}; for (const d of DEV) if (m.devDependencies && okDev(m.devDependencies[d])) dv[d] = m.devDependencies[d];
    if (Object.keys(dv).length) o.devDependencies = dv;
    return { text: canonical(schema, o) };
  });
  write('npm', 'npm registry: the published manifest (package.json) of real packages, crawled from the dependencies of local npm installs (registry.npmjs.org/<name>/latest)', schema, recs, { crawled: all.length, kept: base.length },
    'name ≤ 20 characters, unscoped; version x.y.z; licence, main, types and test command kept when they are among the commonest values; six test-runner and compiler devDependencies kept when their range is ^x.y.z, ~x.y.z, x.y.z, ^x.y or ^x');
}

// ---- pyproject.toml -------------------------------------------------------------------------------------------------------
{
  const all = lines('pypi.jsonl').map((r) => ({ file: r.file, d: r.data || {} }));
  const okName = (n) => typeof n === 'string' && /^[A-Za-z][A-Za-z0-9_.-]{1,23}$/.test(n);
  const okVer = (v) => typeof v === 'string' && (/^[0-9]{1,4}\.[0-9]{1,3}\.[0-9]{1,3}$/.test(v) || /^[0-9]{1,4}\.[0-9]{1,3}$/.test(v));
  const DYN = ['version', 'readme', 'dependencies', 'description', 'optional-dependencies', 'classifiers'];
  const base = all.filter((r) => r.d.project && r.d['build-system'] && typeof r.d['build-system']['build-backend'] === 'string' && Array.isArray(r.d['build-system'].requires) && okName(r.d.project.name));
  const BACK = top(base.map((r) => r.d['build-system']['build-backend']), 9, 5), REQ = top(base.flatMap((r) => r.d['build-system'].requires).filter((x) => typeof x === 'string' && x.length <= 28 && !/["\\]/.test(x)), 24, 3);
  const RP = top(base.map((r) => r.d.project['requires-python']), 10, 3), LIC = top(base.map((r) => r.d.project.license).filter((x) => typeof x === 'string'), 6, 3);
  const schema = { type: 'object', properties: {
    'build-system': { type: 'object', properties: { requires: { type: 'array', items: { enum: REQ }, minItems: 1, maxItems: 3 }, 'build-backend': { enum: BACK } }, required: ['requires', 'build-backend'] },
    project: { type: 'object', properties: {
      name: { type: 'string', pattern: '^[A-Za-z][A-Za-z0-9_.-]{1,23}$' },
      version: { anyOf: [{ type: 'string', pattern: '^[0-9]{1,4}\\.[0-9]{1,3}\\.[0-9]{1,3}$' }, { type: 'string', pattern: '^[0-9]{1,4}\\.[0-9]{1,3}$' }] },
      dynamic: { type: 'array', items: { enum: DYN }, minItems: 1, maxItems: 3 },
      'requires-python': { enum: RP }, license: { enum: LIC },
    }, required: ['name'] },
  }, required: ['build-system', 'project'] };
  const recs = [];
  for (const r of base) {
    const bs = r.d['build-system'], p = r.d.project;
    if (!BACK.includes(bs['build-backend']) || !bs.requires.length || bs.requires.length > 3 || !bs.requires.every((x) => REQ.includes(x))) continue;
    if ('version' in p && !okVer(p.version)) continue;
    if (p.dynamic && (!Array.isArray(p.dynamic) || !p.dynamic.length || p.dynamic.length > 3 || !p.dynamic.every((x) => DYN.includes(x)))) continue;
    const o = { 'build-system': { requires: bs.requires, 'build-backend': bs['build-backend'] }, project: { name: p.name } };
    if ('version' in p) o.project.version = p.version;
    if (p.dynamic) o.project.dynamic = p.dynamic;
    if (RP.includes(p['requires-python'])) o.project['requires-python'] = p['requires-python'];
    if (LIC.includes(p.license)) o.project.license = p.license;
    recs.push({ text: canonical(schema, o) });
  }
  write('pyproject', 'GitHub: the pyproject.toml at the default branch of the source repository of the most-downloaded PyPI projects (top-pypi-packages → PyPI JSON API → raw.githubusercontent.com), its [build-system] and [project] tables written as JSON', schema, recs, { files: all.length, withTables: base.length },
    'requirements, backends, requires-python and licence values kept when among the commonest; name ≤ 24 characters; version x.y or x.y.z or absent');
}

// ---- Docker Compose services --------------------------------------------------------------------------------------------------
{
  const all = lines('compose.jsonl');
  const services = [];
  for (const f of all) { const sv = f.data && typeof f.data === 'object' && f.data.services; if (sv && typeof sv === 'object') for (const s of Object.values(sv)) if (s && typeof s === 'object' && typeof s.image === 'string') services.push(s); }
  const img = (s) => { const m = s.image.match(/^(?:docker\.io\/)?(?:library\/)?([a-z][a-z0-9-]{1,15})(?::([0-9a-z][0-9a-z.-]{0,11}))?$/); return m ? { name: m[1], tag: m[2] || null } : null; };
  const envKeys = (e) => (Array.isArray(e) ? e.map((x) => String(x).split('=')[0]) : e && typeof e === 'object' ? Object.keys(e) : []);
  const volPath = (v) => { if (typeof v !== 'string') return null; const m = v.match(/^([A-Za-z0-9_./-]{1,16}):(\/[A-Za-z0-9_./-]{1,40})$/); return m ? { host: m[1], path: m[2] } : null; };
  const base = services.map((s) => ({ s, i: img(s) })).filter((x) => x.i);
  const NAMES = top(base.map((x) => x.i.name), 24, 10);
  const inN = base.filter((x) => NAMES.includes(x.i.name));
  const ENV = top(inN.flatMap((x) => envKeys(x.s.environment)).filter((k) => /^[A-Z][A-Z0-9_]{1,30}$/.test(k)), 40, 8);
  const PATHS = top(inN.flatMap((x) => (Array.isArray(x.s.volumes) ? x.s.volumes : []).map(volPath).filter(Boolean).map((v) => v.path)), 20, 8);
  const RESTART = ['always', 'unless-stopped', 'on-failure', 'no'];
  const esc = (p) => p.replace(/\./g, '\\.');
  const schema = { type: 'object', properties: {
    image: { anyOf: [{ enum: NAMES }, ...NAMES.map((n) => ({ type: 'string', pattern: `^${n}:[0-9a-z][0-9a-z.-]{0,11}$` }))] },
    restart: { enum: RESTART },
    ports: { type: 'array', items: { type: 'string', pattern: '^[0-9]{2,5}:[0-9]{2,5}$' }, minItems: 1, maxItems: 2 },
    environment: { type: 'array', items: { enum: ENV }, minItems: 1, maxItems: 4 },
    volumes: { type: 'array', items: { anyOf: PATHS.map((p) => ({ type: 'string', pattern: `^[A-Za-z0-9_./-]{1,16}:${esc(p)}$` })) }, minItems: 1, maxItems: 1 },
  }, required: ['image'] };
  const recs = [];
  for (const { s, i } of inN) {
    const o = { image: i.tag ? `${i.name}:${i.tag}` : i.name };
    if (RESTART.includes(String(s.restart))) o.restart = String(s.restart);
    if (s.ports !== undefined) { const ps = (Array.isArray(s.ports) ? s.ports : []).map(String); if (!ps.length || ps.length > 2 || !ps.every((p) => /^[0-9]{2,5}:[0-9]{2,5}$/.test(p))) continue; o.ports = ps; }
    const ek = envKeys(s.environment).filter((k) => ENV.includes(k)); if (ek.length > 4) continue; if (ek.length) o.environment = ek;
    const vs = (Array.isArray(s.volumes) ? s.volumes : []).map(volPath).filter((v) => v && PATHS.includes(v.path)); if (vs.length > 1) continue; if (vs.length) o.volumes = [`${vs[0].host}:${vs[0].path}`];
    recs.push({ text: canonical(schema, o) });
  }
  write('compose', 'GitHub: docker-compose.yml / compose.yaml files of public repositories that run common server images (GitHub code search, fetched raw), one record per service', schema, recs, { files: all.length, services: services.length },
    'one record per service whose image is one of the commonest; ports in host:container form; environment written as the list of its variable names (compose then takes the values from the host); at most one named volume whose container path is among the commonest');
}

// ---- JavaScript functions -----------------------------------------------------------------------------------------------------
{
  const rows = lines('js.jsonl');
  const W = rows.map((r) => ({ r, w: functionWords(r.text) })).filter((x) => x.w && canonicalFunction(x.r.text) === x.r.text);
  const parts = (n) => n.match(/^[a-z_$]+|[A-Z][a-z0-9]*|[A-Z]+(?![a-z])|[0-9]+/g) || [n];
  const count = (f) => { const c = new Map(); for (const { w } of W) for (const k of new Set(f(w))) c.set(k, (c.get(k) || 0) + 1); return c; };
  const ci = count((w) => [...w.params, ...w.reads, ...w.members]), cs = count((w) => w.strings), cn = count((w) => w.numbers), cnames = count((w) => [w.name]);
  const keepW = (w) => [...w.params, ...w.reads, ...w.members].every((x) => ci.get(x) >= 2) && w.strings.every((s) => cs.get(s) >= 2) && w.numbers.every((x) => cn.get(x) >= 2);
  const kept = W.filter((x) => keepW(x.w));
  const idents = [...new Set(kept.flatMap((x) => [...x.w.params, ...x.w.reads, ...x.w.members]))].sort();
  const vocab = { kind: 'js-function', names: [...new Set(kept.map((x) => x.w.name))].sort(), idents, strings: [...new Set(kept.flatMap((x) => x.w.strings))].sort(), numbers: [...new Set(kept.flatMap((x) => x.w.numbers))].sort() };
  write('js', 'npm packages installed on this machine (permissive licences only: MIT, ISC, BSD, Apache-2.0, 0BSD, BlueOak, Unlicense, CC0): every single-return function the bounded grammar holds, written the canonical way', vocab, kept.map((x) => ({ text: x.r.text })),
    { functions: rows.length, packagesRead: [...new Set(rows.map((r) => `${r.pkg}@${r.version}`))].length, licences: Object.fromEntries([...new Set(kept.map((x) => x.r.license))].sort().map((l) => [l, kept.filter((x) => x.r.license === l).length])),
      // every package a kept function comes from, with its licence (the notice the licences ask for)
      packages: [...new Set(kept.map((x) => `${x.r.pkg}@${x.r.version} (${x.r.license})`))].sort() },
    'every identifier, string and number in a kept function occurs in at least two functions of the corpus (the vocabulary); function names are kept whole');
  void cnames; void parts;
}
