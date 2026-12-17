import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { REAL, realRuleRate, corpusExamples, rulesNpm, rulesPyproject, rulesCompose, rulesJs, RUNNERS, BACKEND_PACKAGE, IMAGE_PORTS, ENV_PREFIX, PATH_IMAGE, TYPEOF_NAMES } from '../src/real.mjs';
import { buildSpec } from '../src/schema.mjs';
import { judge } from '../src/judge.mjs';

const J = (o) => JSON.stringify(o);

test('npm: a test runner is installed; types sit beside main', () => {
  assert.deepEqual(rulesNpm(J({ name: 'a', scripts: { test: 'mocha test' }, devDependencies: { mocha: '^10.0.0' } })), [1, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', scripts: { test: 'mocha' }, devDependencies: { jest: '^29.0.0' } })), [0, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', scripts: { test: 'mocha' } })), [0, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', scripts: { test: 'npm run x' } })), [0, 0], 'not a runner: no rule');
  assert.deepEqual(rulesNpm(J({ name: 'a', main: './lib/index.js', types: 'lib/index.d.ts' })), [1, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', main: 'index.js', types: './index.d.ts' })), [1, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', main: 'dist/index.js', types: 'index.d.ts' })), [0, 1]);
  assert.deepEqual(rulesNpm(J({ name: 'a', main: 'dist/index.js' })), [0, 0]);
  assert.deepEqual(rulesNpm(J({ scripts: { test: 'tap' }, devDependencies: { tap: '1.0.0' }, main: 'a/b.js', types: 'c/b.d.ts' })), [1, 2]);
  assert.deepEqual(rulesNpm('nope'), [0, 0]); assert.deepEqual(rulesNpm('[1]'), [0, 0]); assert.deepEqual(rulesNpm('null'), [0, 0]);
  assert.deepEqual(rulesNpm(J({ scripts: { test: 5 }, devDependencies: 'x' })), [0, 0]);
  assert.deepEqual(RUNNERS, ['mocha', 'vitest', 'tape', 'jest', 'tap']);
});

test('pyproject: the backend\'s package is required; the version is declared exactly once', () => {
  const doc = (backend, requires, project) => J({ 'build-system': { requires, 'build-backend': backend }, project });
  assert.deepEqual(rulesPyproject(doc('hatchling.build', ['hatchling', 'hatch-vcs'], { name: 'x', dynamic: ['version'] })), [2, 2]);
  assert.deepEqual(rulesPyproject(doc('hatchling.build', ['setuptools'], { name: 'x', version: '1.0' })), [1, 2]);
  assert.deepEqual(rulesPyproject(doc('poetry.core.masonry.api', ['poetry_core>=1.0.0'], { name: 'x' })), [1, 2], 'no version at all breaks the second');
  assert.deepEqual(rulesPyproject(doc('flit_core.buildapi', ['flit_core >=3.2,<4'], { name: 'x', version: '1.0', dynamic: ['version'] })), [1, 2], 'both breaks it');
  assert.deepEqual(rulesPyproject(doc('setuptools.build_meta', ['setuptools>=77', 'wheel'], { name: 'x', version: '2.0.1', dynamic: ['readme'] })), [2, 2]);
  assert.deepEqual(rulesPyproject(doc('somewhere.else', ['x'], { name: 'x', version: '1.0' })), [1, 1], 'an unknown backend: no rule');
  assert.deepEqual(rulesPyproject(doc('maturin', 'maturin', { name: 'x', version: '1.0' })), [1, 1]);
  assert.deepEqual(rulesPyproject(J({ project: { name: 'x', version: '1' } })), [1, 1]);
  assert.deepEqual(rulesPyproject(J({ 'build-system': { requires: ['uv_build>=0.8'], 'build-backend': 'uv_build' }, project: 'x' })), [1, 1]);
  assert.deepEqual(rulesPyproject('{'), [0, 0]);
  assert.equal(BACKEND_PACKAGE['scikit_build_core.build'], 'scikit-build-core'); assert.equal(Object.keys(BACKEND_PACKAGE).length, 9);
});

test('compose: the image\'s port, its environment, its data path', () => {
  assert.deepEqual(rulesCompose(J({ image: 'postgres:16', ports: ['5433:5432'], environment: ['POSTGRES_PASSWORD', 'TZ'], volumes: ['db:/var/lib/postgresql/data'] })), [3, 3]);
  assert.deepEqual(rulesCompose(J({ image: 'redis', ports: ['5432:5432'], environment: ['POSTGRES_USER'], volumes: ['x:/var/lib/mysql'] })), [0, 3]);
  assert.deepEqual(rulesCompose(J({ image: 'mariadb:11', environment: ['MYSQL_ROOT_PASSWORD', 'MARIADB_DATABASE'], volumes: ['d:/var/lib/mysql'] })), [3, 3]);
  assert.deepEqual(rulesCompose(J({ image: 'mysql:8', environment: ['MARIADB_DATABASE'] })), [0, 1]);
  assert.deepEqual(rulesCompose(J({ image: 'node:20', ports: ['3000:3000'], volumes: ['./app:/app'] })), [0, 0], 'no rule for an image with no fixed port, a path with no owner');
  assert.deepEqual(rulesCompose(J({ image: 'nginx:alpine', ports: ['8080:80', '9:9'] })), [1, 1], 'the first mapping decides');
  assert.deepEqual(rulesCompose(J({ image: 'minio', volumes: ['m:/data'] })), [1, 1]);
  assert.deepEqual(rulesCompose(J({ image: 'x', volumes: ['b:/bitnami'] })), [0, 0], 'a path with an empty owner list is not ruled on');
  assert.deepEqual(rulesCompose(J({ image: 'postgres', ports: [] })), [0, 0]);
  assert.deepEqual(rulesCompose(J({ image: 5 })), [0, 0]); assert.deepEqual(rulesCompose('x'), [0, 0]);
  assert.deepEqual(IMAGE_PORTS.mongo, [27017]); assert.ok(ENV_PREFIX.length > 15); assert.deepEqual(PATH_IMAGE['/data/db'], ['mongo']);
});

test('js: every parameter read, typeof compared with a real type name, new on a capitalised name', () => {
  assert.deepEqual(rulesJs("function f(a, b) {\n  return a + b;\n}"), [1, 1]);
  assert.deepEqual(rulesJs("function f(a, b) {\n  return a + 1;\n}"), [0, 1]);
  assert.deepEqual(rulesJs('function f() {\n  return 1;\n}'), [0, 0]);
  assert.deepEqual(rulesJs("function f(a) {\n  return typeof a === 'string';\n}"), [2, 2]);
  assert.deepEqual(rulesJs("function f(a) {\n  return typeof a !== 'strng';\n}"), [1, 2]);
  assert.deepEqual(rulesJs("function f(a) {\n  return typeof a == b;\n}"), [1, 1], 'not compared with a string: no rule');
  assert.deepEqual(rulesJs("function f(a) {\n  return 'x' === typeof a;\n}"), [1, 1], 'only the typeof-first order is ruled on');
  assert.deepEqual(rulesJs("function f(a) {\n  return typeof a + 'x';\n}"), [1, 1]);
  assert.deepEqual(rulesJs("function f(a) {\n  return typeof a === -'x';\n}"), [1, 1]);
  assert.deepEqual(rulesJs('function f(a) {\n  return new Map(a);\n}'), [2, 2]);
  assert.deepEqual(rulesJs('function f(a) {\n  return new map(a);\n}'), [1, 2]);
  assert.deepEqual(rulesJs('function f(x) {\n  return x(new Foo, new bar);\n}'), [2, 3], 'arguments are walked');
  assert.deepEqual(rulesJs('function f(a) {\n  return (new Foo + new bar)(a);\n}'), [2, 3], 'parentheses are walked');
  assert.deepEqual(rulesJs("function f() {\n  return new 'x';\n}"), [0, 0], 'new on a non-name: no rule');
  assert.deepEqual(rulesJs('nope'), [0, 0]);
  assert.equal(TYPEOF_NAMES.length, 8);
});

test('rates, the preset table, the corpus as buildSpec reads it', () => {
  assert.equal(realRuleRate('js', ['function f(a) {\n  return a;\n}', 'function f(a) {\n  return 1;\n}']), 0.5);
  assert.equal(realRuleRate('js', ['function f() {\n  return 1;\n}']), null);
  assert.equal(realRuleRate('nope', []), null); assert.equal(realRuleRate('npm', 'x'), null);
  assert.deepEqual(Object.keys(REAL), ['npm', 'pyproject', 'compose', 'js']);
  assert.deepEqual(Object.values(REAL).map((p) => p.kind), ['json', 'json', 'json', 'jsfn']);
  assert.equal(REAL.compose.rules, rulesCompose);
  assert.equal(corpusExamples(['a', 'b'], 'json'), 'a\nb'); assert.equal(corpusExamples(['a', 'b'], 'jsfn'), 'a\n\nb'); assert.equal(corpusExamples(null, 'json'), '');
});

test('the sealed corpora: every record fits its schema, passes the judge, and the held-out split is the hash\'s', () => {
  for (const id of Object.keys(REAL)) {
    const d = JSON.parse(readFileSync(new URL(`../data/corpus/${id}.corpus.json`, import.meta.url), 'utf8'));
    assert.equal(d.preset, id); assert.equal(d.counts.train, d.train.length); assert.equal(d.counts.heldOut, d.heldOut.length);
    assert.ok(d.train.length >= 300 && d.heldOut.length >= 60, id);
    const train = new Set(d.train); assert.ok(d.heldOut.every((t) => !train.has(t)), `${id}: no held-out record is a training record`);
    const sample = [...d.train.slice(0, 150), ...d.heldOut.slice(0, 50)];
    const b = buildSpec({ kind: REAL[id].kind, source: JSON.stringify(d.schema), examples: corpusExamples(sample, REAL[id].kind) });
    assert.ok(!b.error, b.error); assert.equal(b.rejected.length, 0, id); assert.equal(b.grids.length, sample.length);
    for (const t of b.texts) assert.equal(judge(b.spec, t).verdict, 'ACCEPT', `${id}: ${t}`);
    assert.ok(realRuleRate(id, d.train) >= 0.85, `${id}: real data follows its regularities (${realRuleRate(id, d.train)})`);
  }
});

test('rules on what is not an object, and rates on what is not a list', () => {
  for (const t of ['5', '"s"', '[1]', 'true', 'null']) { assert.deepEqual(rulesPyproject(t), [0, 0], t); assert.deepEqual(rulesNpm(t), [0, 0], t); assert.deepEqual(rulesCompose(t), [0, 0], t); }
  assert.deepEqual(rulesNpm(J({ scripts: { test: 'mocha' }, devDependencies: 'x' })), [0, 1], 'a devDependencies that is not an object counts as empty');
  assert.deepEqual(rulesNpm(J({ scripts: { test: 'tap' }, devDependencies: null })), [0, 1]);
  assert.deepEqual(rulesNpm(J({ scripts: null, main: 'a.js', types: 'a.d.ts' })), [1, 1]);
  assert.equal(realRuleRate('npm', 5), null); assert.equal(realRuleRate('npm', null), null); assert.equal(realRuleRate('npm', 'x'), null);
});
