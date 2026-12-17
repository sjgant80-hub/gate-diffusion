// presets.mjs — four ready-made schemas, each with a seeded generator of training examples and the hidden regularities
// those examples follow. The schema is what the GATE enforces; the regularities are what only LEARNING can pick up (the
// gate does not know them). So "does the model follow the regularities more often than the gate alone does?" measures what
// the network learned, apart from what the gate guarantees.
//   package   a package.json manifest — also re-checked by femto-cube's exact config validator
//   service   a deployment config
//   code      a JavaScript function from a template — also re-checked by the JavaScript engine's own parser
//   dotcube   a Konomi dot-cube BLOCK (Thomas Frumkin's dot protocol): six clusters × six cells of 2×3 dots
// Pure: seeded generators, no I/O.
import { mulberry32 } from '../vendor/stitch/kernel.mjs';
import { cellText, cellValue } from './schema.mjs';

const pick = (rng, a) => a[Math.floor(rng() * a.length)];
const chance = (rng, p) => rng() < p;

// ---- package.json -----------------------------------------------------------------------------------------------------------
const PKG_SCHEMA = {
  type: 'object',
  properties: {
    name: { type: 'string', pattern: '^[a-z][a-z0-9-]{2,13}$' },
    version: { anyOf: [{ type: 'string', pattern: '^[0-9]\\.[0-9]\\.[0-9]$' }, { type: 'string', pattern: '^[0-9]\\.[1-9][0-9]\\.[0-9]$' }] },
    private: { type: 'boolean' },
    type: { enum: ['module', 'commonjs'] },
    scripts: { type: 'object', properties: { test: { enum: ['node --test', 'vitest run', 'jest'] }, build: { enum: ['vite build', 'tsc', 'esbuild src/index.js'] }, start: { enum: ['node index.js', 'node src/server.js', 'vite'] } }, required: ['test'] },
    dependencies: { type: 'object', properties: { express: { enum: ['^4.19.2', '^5.1.0'] }, react: { enum: ['^18.3.1', '^19.1.0'] }, zod: { enum: ['^3.23.8'] }, lodash: { enum: ['^4.17.21'] } } },
  },
  required: ['name', 'version', 'type', 'scripts'],
};
const PKG_A = ['acme', 'data', 'fast', 'tiny', 'swift', 'ledger', 'pixel', 'cloud', 'mesh', 'sun', 'river', 'quill', 'nova', 'atlas', 'cedar', 'echo'];
const PKG_B = ['ui', 'kit', 'api', 'dash', 'store', 'sync', 'core', 'web', 'lab', 'hub', 'flow', 'grid'];
function genPackage(rng) {
  const kind = pick(rng, ['web', 'api', 'lib', 'cli']), name = pick(rng, PKG_A) + (chance(rng, 0.8) ? '-' : '') + (kind === 'cli' ? 'cli' : pick(rng, PKG_B));
  const major = Math.floor(rng() * 4), minor = chance(rng, 0.3) ? 10 + Math.floor(rng() * 15) : Math.floor(rng() * 10);
  const o = { name: name.slice(0, 14), version: `${major}.${minor}.${Math.floor(rng() * 10)}` };
  if (kind === 'web') o.private = true;
  o.type = kind === 'cli' ? 'commonjs' : 'module';
  const s = { test: o.type === 'module' ? (kind === 'web' ? 'vitest run' : 'node --test') : 'jest' };
  if (kind === 'web') { s.build = 'vite build'; s.start = 'vite'; }
  if (kind === 'api') s.start = 'node src/server.js';
  if (kind === 'lib') s.build = pick(rng, ['tsc', 'esbuild src/index.js']);
  if (kind === 'cli') s.start = 'node index.js';
  o.scripts = s;
  const d = {};
  if (kind === 'api') { d.express = pick(rng, ['^4.19.2', '^5.1.0']); if (chance(rng, 0.6)) d.zod = '^3.23.8'; }
  if (kind === 'web') { d.react = pick(rng, ['^18.3.1', '^19.1.0']); if (chance(rng, 0.4)) d.zod = '^3.23.8'; }
  if (kind === 'lib' && chance(rng, 0.5)) d.lodash = '^4.17.21';
  if (Object.keys(d).length) o.dependencies = d;
  return JSON.stringify(o);
}
function rulesPackage(text) {
  let o; try { o = JSON.parse(text); } catch { return [0, 0]; }
  const r = [], s = o.scripts || {}, d = o.dependencies || {};
  if (d.react) r.push(s.build === 'vite build' && s.start === 'vite' && o.private === true);
  if (d.express) r.push(s.start === 'node src/server.js' && !d.react);
  if (o.type === 'commonjs') r.push(s.test === 'jest');
  if (o.type === 'module') r.push(s.test !== 'jest');
  if (/cli$/.test(o.name || '')) r.push(o.type === 'commonjs' && s.start === 'node index.js');
  return [r.filter(Boolean).length, r.length];
}

// ---- service config ----------------------------------------------------------------------------------------------------------
const SVC_SCHEMA = {
  type: 'object',
  properties: {
    service: { enum: ['api', 'web', 'worker', 'auth', 'billing', 'search'] },
    env: { enum: ['dev', 'staging', 'prod'] },
    region: { enum: ['eu-west', 'us-east', 'ap-south'] },
    replicas: { type: 'integer', minimum: 1, maximum: 12 },
    memoryMb: { type: 'integer', minimum: 128, maximum: 8192 },
    port: { type: 'integer', minimum: 1024, maximum: 9999 },
    debug: { type: 'boolean' },
    owner: { type: 'string', pattern: '^[a-z]{3,8}$' },
  },
  required: ['service', 'env', 'region', 'replicas', 'memoryMb', 'debug', 'owner'],
};
const SVC_PORT = { api: 8080, web: 3000, auth: 9000, billing: 7070, search: 9200 };
const OWNERS = ['platform', 'payments', 'growth', 'core', 'data', 'infra', 'search', 'identity', 'mobile', 'edge'];
function genService(rng) {
  const service = pick(rng, Object.keys(SVC_PORT).concat('worker')), env = pick(rng, ['dev', 'staging', 'prod']);
  const replicas = env === 'prod' ? 3 + Math.floor(rng() * 10) : env === 'staging' ? 2 : 1;
  const memoryMb = env === 'prod' ? pick(rng, [1024, 2048, 4096, 8192]) : pick(rng, [128, 256, 512]);
  const o = { service, env, region: pick(rng, ['eu-west', 'us-east', 'ap-south']), replicas, memoryMb };
  if (service !== 'worker') o.port = SVC_PORT[service];
  o.debug = env === 'dev';
  o.owner = (pick(rng, OWNERS) + (chance(rng, 0.3) ? pick(rng, ['ops', 'eng', 'x']) : '')).slice(0, 8);
  return JSON.stringify(o);
}
function rulesService(text) {
  let o; try { o = JSON.parse(text); } catch { return [0, 0]; }
  const r = [];
  if (o.env === 'prod') r.push(o.replicas >= 3 && o.debug === false && o.memoryMb >= 1024);
  if (o.env === 'dev') r.push(o.replicas === 1 && o.debug === true && o.memoryMb <= 512);
  if (o.env === 'staging') r.push(o.replicas === 2 && o.debug === false);
  if (o.service === 'worker') r.push(!('port' in o)); else if (o.service) r.push(o.port === SVC_PORT[o.service]);
  return [r.filter(Boolean).length, r.length];
}

// ---- JavaScript function from a template ----------------------------------------------------------------------------------------
const CODE_TEMPLATE = 'function {{ident:3-10}}({{idents:1-3}}) {\n  var {{ident:1-6}} = {{ident:1-6}} {{one:+|-|*|/}} {{int:0-99}};\n  return {{ident:1-6}};\n}';
const OPS = [['add', '+'], ['plus', '+'], ['sub', '-'], ['minus', '-'], ['scale', '*'], ['times', '*'], ['div', '/'], ['split', '/']];
const NOUNS = ['Tax', 'Fee', 'Rate', 'Cost', 'Total', 'Price', 'Tip', 'Score', 'Count', 'Step'];
const VARS = ['x', 'y', 'n', 'v', 'a', 'b', 'qty', 'base', 'amt', 'sum', 'val', 'num'];
function genCode(rng) {
  const [verb, op] = pick(rng, OPS), name = (verb + pick(rng, NOUNS)).slice(0, 10);
  const k = 1 + Math.floor(rng() * 3), params = [];
  while (params.length < k) { const v = pick(rng, VARS); if (!params.includes(v)) params.push(v); }
  const out = pick(rng, ['out', 'res', 'r', 'total', 'next', 'value']);
  return `function ${name}(${params.join(', ')}) {\n  var ${out} = ${params[0]} ${op} ${Math.floor(rng() * 100)};\n  return ${out};\n}`;
}
function rulesCode(text) {
  const m = String(text).match(/^function (\w+)\(([^)]*)\) \{\n {2}var (\w+) = (\w+) (.) (\d+);\n {2}return (\w+);\n\}$/);
  if (!m) return [0, 0];
  const [, name, params, out, use, op, , ret] = m, r = [];
  r.push(ret === out);
  r.push(params.split(', ')[0] === use);
  const verb = OPS.find(([v]) => name.startsWith(v));
  if (verb) r.push(verb[1] === op);
  return [r.filter(Boolean).length, r.length];
}

// ---- Konomi dot-cube BLOCK ----------------------------------------------------------------------------------------------------
// Values named as in Thomas Frumkin's KONOMI DOT PROTOCOL: the six rings alone (R0 32 … R5 1), process 42, evaluate 21,
// golden 36, theta 55, all rings 63, silence 0, and the spine primes 2 3 5 7 11 13 17.
const NAMES = { convergence: 32, bloom: 16, function: 8, compression: 4, orchestrator: 2, phase: 1, process: 42, evaluate: 21, golden: 36, theta: 55, 'all rings': 63, silence: 0, 'prime 3': 3, 'prime 5': 5, 'prime 7': 7, 'prime 11': 11, 'prime 13': 13, 'prime 17': 17 };
const ROLE = { ground: ['convergence', 'golden', 'theta', 'silence'], signal: ['bloom', 'evaluate', 'process', 'all rings'], gate: ['function', 'process', 'prime 11', 'prime 13'], heart: ['compression', 'prime 5', 'prime 7', 'all rings'], voice: ['orchestrator', 'prime 3', 'golden', 'silence'], mirror: ['phase', 'prime 17', 'evaluate', 'silence'] };
const RING_KEYS = Object.keys(ROLE);
const CLUSTERS = ['sender', 'receiver', 'function', 'payload', 'context', 'routing'];
const DOT_VOCAB = { kind: 'konomi-dot-cube', names: NAMES, clusters: CLUSTERS.map((name) => ({ name, cells: ROLE })) };
const v = (n) => NAMES[n];
function genDotcube(rng) {
  // the sender's signal cell decides the heart cell (priority) and the mirror cell (verification) across the block
  const signal = pick(rng, ROLE.signal), urgent = signal === 'all rings' || signal === 'evaluate';
  const rows = CLUSTERS.map((name, ci) => {
    const cell = RING_KEYS.map((r) => v(pick(rng, ROLE[r])));
    cell[1] = ci === 0 ? v(signal) : cell[1];
    cell[3] = urgent ? v('all rings') : v(pick(rng, ['compression', 'prime 5', 'prime 7']));
    cell[5] = urgent ? v('phase') : cell[5];
    if (name === 'function') { cell[2] = v(pick(rng, ['process', 'function'])); }
    if (name === 'routing') { cell[4] = cell[2] === v('process') ? v('orchestrator') : cell[4]; }
    if (name === 'routing' && rng() < 0.7) { cell[0] = v('convergence'); cell[4] = v('orchestrator'); }
    return `${name} ${cellText(cell[0])} ${cellText(cell[1])}|${cellText(cell[2])} ${cellText(cell[3])}|${cellText(cell[4])} ${cellText(cell[5])}`;
  });
  return rows.join('\n');
}
function rulesDotcube(text) {
  const rows = String(text).split('\n').map((l) => l.split(' ').slice(1).join(' ').split(/[ |]/).map(cellValue));
  if (rows.length !== 6 || rows.some((r) => r.length !== 6 || r.some((x) => x < 0))) return [0, 0];
  const signal = rows[0][1], urgent = signal === v('all rings') || signal === v('evaluate'), r = [];
  r.push(rows.every((row) => (urgent ? row[3] === v('all rings') : row[3] !== v('all rings'))));
  if (urgent) r.push(rows.every((row) => row[5] === v('phase')));
  r.push(rows[2][2] === v('process') || rows[2][2] === v('function'));
  return [r.filter(Boolean).length, r.length];
}

export const PRESETS = Object.freeze({
  package: { id: 'package', title: 'package.json manifest', kind: 'json', source: JSON.stringify(PKG_SCHEMA, null, 1), oracle: 'package', gen: genPackage, rules: rulesPackage },
  service: { id: 'service', title: 'Service deployment config', kind: 'json', source: JSON.stringify(SVC_SCHEMA, null, 1), gen: genService, rules: rulesService },
  code: { id: 'code', title: 'JavaScript function', kind: 'template', source: CODE_TEMPLATE, lang: 'js', gen: genCode, rules: rulesCode },
  dotcube: { id: 'dotcube', title: 'Konomi dot-cube block', kind: 'dotcube', source: JSON.stringify(DOT_VOCAB, null, 1), gen: genDotcube, rules: rulesDotcube },
});
/** examples(id, n, seed) → n example strings from a preset's generator (one per line for JSON, --- between the others) */
export function examples(id, n, seed) {
  const p = PRESETS[id]; if (!p || !(n > 0)) return [];
  const rng = mulberry32((seed >>> 0) || 1); return Array.from({ length: Math.min(n, 100000) }, () => p.gen(rng));
}
export function joinExamples(id, list) { const p = PRESETS[id]; return p && p.kind === 'json' ? list.join('\n') : list.join('\n---\n'); }
/** ruleRate(id, texts) → the share of applicable regularities the texts follow (null when none applied) */
export function ruleRate(id, texts) {
  const p = PRESETS[id]; if (!p || !Array.isArray(texts)) return null;
  let ok = 0, all = 0; for (const t of texts) { const [a, b] = p.rules(t); ok += a; all += b; }
  return all ? ok / all : null;
}
