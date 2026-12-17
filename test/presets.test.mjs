import { test } from 'node:test';
import assert from 'node:assert/strict';
import { PRESETS, examples, joinExamples, ruleRate } from '../src/presets.mjs';
import { buildSpec, cellText } from '../src/schema.mjs';
import { judge } from '../src/judge.mjs';

test('every preset compiles, reads all its own examples, and every example passes the independent judge', () => {
  for (const id of Object.keys(PRESETS)) {
    const p = PRESETS[id], ex = examples(id, 60, 31), b = buildSpec({ kind: p.kind, source: p.source, examples: joinExamples(id, ex), oracle: p.oracle, lang: p.lang });
    assert.ok(!b.error, `${id}: ${b.error}`); assert.equal(b.grids.length, 60, id); assert.equal(b.rejected.length, 0, id);
    for (const t of b.texts) assert.deepEqual(judge(b.spec, t), { verdict: 'ACCEPT', findings: [] }, `${id}: ${t}`);
    assert.ok(ruleRate(id, ex) >= 0.95, `${id} data follows its own regularities: ${ruleRate(id, ex)}`);
  }
  assert.deepEqual(Object.keys(PRESETS), ['package', 'service', 'code', 'dotcube']);
  assert.equal(PRESETS.package.oracle, 'package'); assert.equal(PRESETS.code.lang, 'js'); assert.equal(PRESETS.dotcube.kind, 'dotcube');
});

test('generators are seeded and varied', () => {
  assert.deepEqual(examples('service', 5, 7), examples('service', 5, 7)); assert.notDeepEqual(examples('service', 5, 7), examples('service', 5, 8));
  assert.deepEqual(examples('nope', 3, 1), []); assert.deepEqual(examples('code', 0, 1), []); assert.equal(examples('code', 3, 0).length, 3);
  for (const id of Object.keys(PRESETS)) assert.ok(new Set(examples(id, 50, 3)).size > 30, id);
  assert.equal(joinExamples('service', ['a', 'b']), 'a\nb'); assert.equal(joinExamples('code', ['a', 'b']), 'a\n---\nb'); assert.equal(joinExamples('zzz', ['a']), 'a\n---\na'.slice(0, 1));
});

test('the regularities: what follows them scores 1, what breaks them scores below, garbage scores nothing', () => {
  assert.equal(ruleRate('service', ['{"service":"api","env":"prod","region":"eu-west","replicas":3,"memoryMb":1024,"port":8080,"debug":false,"owner":"core"}']), 1);
  assert.equal(ruleRate('service', ['{"service":"api","env":"prod","region":"eu-west","replicas":2,"memoryMb":1024,"port":8080,"debug":false,"owner":"core"}']), 0.5);
  assert.equal(ruleRate('service', ['{"service":"worker","env":"dev","replicas":1,"memoryMb":512,"debug":true}']), 1);
  assert.equal(ruleRate('service', ['{"service":"worker","env":"dev","replicas":1,"memoryMb":1024,"port":3000,"debug":true}']), 0);
  assert.equal(ruleRate('service', ['{"service":"web","env":"staging","replicas":2,"debug":false,"port":3000}']), 1);
  assert.equal(ruleRate('service', ['{"service":"web","env":"staging","replicas":2,"debug":true,"port":3001}']), 0);
  assert.equal(ruleRate('package', ['{"name":"acme-ui","type":"module","private":true,"scripts":{"test":"vitest run","build":"vite build","start":"vite"},"dependencies":{"react":"^18.3.1"}}']), 1);
  assert.equal(ruleRate('package', ['{"name":"acme-ui","type":"module","scripts":{"test":"jest","build":"tsc","start":"vite"},"dependencies":{"react":"^18.3.1","express":"^4.19.2"}}']), 0);
  assert.equal(ruleRate('package', ['{"name":"tool-cli","type":"commonjs","scripts":{"test":"jest","start":"node index.js"}}']), 1);
  assert.equal(ruleRate('package', ['{"name":"tool-cli","type":"module","scripts":{"test":"jest"}}']), 0);
  assert.equal(ruleRate('package', ['{"name":"x","type":"commonjs","scripts":{"test":"node --test"}}']), 0);
  assert.equal(ruleRate('package', ['{"name":"api","scripts":{},"dependencies":{"express":"^5.1.0"}}']), 0);
  assert.equal(ruleRate('package', ['{"name":"api","scripts":{"start":"node src/server.js"},"dependencies":{"express":"^5.1.0"}}']), 1);
  assert.equal(ruleRate('code', ['function addTax(x, y) {\n  var out = x + 5;\n  return out;\n}']), 1);
  assert.equal(ruleRate('code', ['function addTax(x, y) {\n  var out = y - 5;\n  return res;\n}']), 0);
  assert.equal(ruleRate('code', ['function pickTax(x) {\n  var out = x * 5;\n  return out;\n}']), 1);
  assert.equal(ruleRate('code', ['function divCost(n) {\n  var r = n / 9;\n  return r;\n}']), 1);
  const C = cellText, row = (name, c) => `${name} ${C(c[0])} ${C(c[1])}|${C(c[2])} ${C(c[3])}|${C(c[4])} ${C(c[5])}`;
  const calm = ['sender', 'receiver', 'function', 'payload', 'context', 'routing'].map((n, i) => row(n, [32, i === 0 ? 16 : 42, i === 2 ? 42 : 8, 5, 2, 17])).join('\n');
  assert.equal(ruleRate('dotcube', [calm]), 1);
  const urgent = ['sender', 'receiver', 'function', 'payload', 'context', 'routing'].map((n, i) => row(n, [32, i === 0 ? 63 : 42, 8, 63, 2, 1])).join('\n');
  assert.equal(ruleRate('dotcube', [urgent]), 1);
  assert.equal(ruleRate('dotcube', [urgent.replace(/\|○○○○○● /, '|●●●●●● ')]), 1);
  assert.equal(ruleRate('dotcube', [calm.replace('function ' + C(32) + ' ' + C(42) + '|' + C(42), 'function ' + C(32) + ' ' + C(42) + '|' + C(11))]), 0.5);
  const urgentBroken = urgent.split('\n').map((l, i) => (i === 3 ? row('payload', [32, 42, 8, 5, 2, 0]) : l)).join('\n');
  assert.ok(ruleRate('dotcube', [urgentBroken]) < 0.4);
  for (const id of Object.keys(PRESETS)) { assert.equal(ruleRate(id, ['not it']), null); assert.equal(ruleRate(id, []), null); }
  assert.equal(ruleRate('dotcube', ['a\nb']), null); assert.equal(ruleRate('dotcube', [calm.replace(C(16), '●●')]), null);
  assert.equal(ruleRate('nope', ['x']), null); assert.equal(ruleRate('code', 'x'), null);
  assert.equal(ruleRate('service', ['{"service":"api"}', '{"env":"dev","replicas":1,"debug":true,"memoryMb":256}']), 0.5);
});

test('each generator is locked: the same seed gives the same examples, byte for byte', async () => {
  const { createHash } = await import('node:crypto');
  const GOLD = { package: '061602d915495d07d6b6777edd8577e18dd87b904c53b6c5ea204d49d619acf7', service: '23abd94344a78f96317f77912ef15b70e475e3d946abe7865486e42b4be47521', code: 'd36c23b26d65f7943a7ca57c8002a6876f7fdcb6e9c4765167141241671f7cf4', dotcube: 'ad9d5590ff6499741f949046da43b9e76d9f3f3304b4b570a14b4a15a3d0226a' };
  for (const [id, h] of Object.entries(GOLD)) assert.equal(createHash('sha256').update(examples(id, 300, 5).join('\n')).digest('hex'), h, id);
});

test('each regularity is checked conjunct by conjunct', () => {
  const P = (o) => ruleRate('package', [JSON.stringify(o)]);
  assert.equal(P({ name: 'w', type: 'module', private: false, scripts: { test: 'vitest run', build: 'vite build', start: 'node index.js' }, dependencies: { react: '^18.3.1' } }), 0.5, 'react: the start must be vite');
  assert.equal(P({ name: 'w', type: 'module', private: true, scripts: { test: 'vitest run', build: 'tsc', start: 'vite' }, dependencies: { react: '^18.3.1' } }), 0.5, 'react: the build must be vite build');
  assert.equal(P({ name: 'w', type: 'module', scripts: { test: 'vitest run', build: 'vite build', start: 'vite' }, dependencies: { react: '^18.3.1' } }), 0.5, 'react: the package must be private');
  assert.equal(P({ name: 'x-cli', type: 'commonjs', scripts: { test: 'jest' } }), 0.5, 'a cli needs its start script');
  assert.equal(P({ name: 'x-cli', type: 'module', scripts: { test: 'node --test', start: 'node index.js' } }), 0.5, 'a cli is commonjs');
  assert.equal(P({ type: 'module', scripts: { test: 'node --test' } }), 1, 'no name: the cli rule does not apply');
  const C = cellText, row = (name, c) => `${name} ${C(c[0])} ${C(c[1])}|${C(c[2])} ${C(c[3])}|${C(c[4])} ${C(c[5])}`;
  const silent = ['sender', 'receiver', 'function', 'payload', 'context', 'routing'].map((n, i) => row(n, [0, i === 0 ? 16 : 42, i === 2 ? 42 : 8, 5, 0, 0])).join('\n');
  assert.equal(ruleRate('dotcube', [silent]), 1, 'silence (0) is a real cell value');
});
