import { test } from 'node:test';
import assert from 'node:assert/strict';
import { judge, checkJson, matchTemplate, parsesAsJs, readDotcube } from '../src/judge.mjs';
import { cellText } from '../src/schema.mjs';

test('checkJson walks the schema over the parsed value', () => {
  const s = { type: 'object', properties: { s: { type: 'string', minLength: 2, maxLength: 3, pattern: '^[a-z]+$' }, i: { type: 'integer', minimum: 1, maximum: 5 }, n: { type: 'number', multipleOf: 0.5, minimum: 0, maximum: 2 }, b: { type: 'boolean' }, z: { type: 'null' }, a: { type: 'array', items: { enum: [1, 'x'] }, minItems: 1, maxItems: 2 }, c: { const: { k: [1] } }, u: { anyOf: [{ type: 'boolean' }, { type: 'integer' }] }, t: { type: ['string', 'null'] } }, required: ['s', 'i'] };
  assert.deepEqual(checkJson(s, { s: 'ab', i: 1, n: 1.5, b: false, z: null, a: [1, 'x'], c: { k: [1] }, u: 3, t: null }), []);
  assert.deepEqual(checkJson(s, { s: 'abc', i: 5, u: true, t: 'q' }), []);
  const f = (v) => checkJson(s, { s: 'ab', i: 2, ...v });
  assert.deepEqual(f({ s: 'a' }), ['$.s: shorter than minLength']);
  assert.deepEqual(f({ s: 'abcd' }), ['$.s: longer than maxLength']);
  assert.deepEqual(f({ s: 'A1' }), ['$.s: does not match the pattern']);
  assert.deepEqual(f({ s: 3 }), ['$.s: not a string']);
  assert.deepEqual(f({ i: 0 }), ['$.i: below minimum']); assert.deepEqual(f({ i: 6 }), ['$.i: above maximum']); assert.deepEqual(f({ i: 1.5 }), ['$.i: not an integer']);
  assert.deepEqual(f({ n: 0.7 }), ['$.n: not a multiple of 0.5']); assert.deepEqual(f({ n: '1' }), ['$.n: not a number']); assert.deepEqual(f({ n: 2.5 }), ['$.n: above maximum']); assert.deepEqual(f({ n: -0.5 }), ['$.n: below minimum']);
  assert.deepEqual(f({ b: 0 }), ['$.b: not a boolean']); assert.deepEqual(f({ z: 0 }), ['$.z: not null']);
  assert.deepEqual(f({ a: [] }), ['$.a: fewer than minItems']); assert.deepEqual(f({ a: [1, 1, 1] }), ['$.a: more than maxItems']); assert.deepEqual(f({ a: [2] }), ['$.a[0]: not in the enum']); assert.deepEqual(f({ a: {} }), ['$.a: not an array']);
  assert.deepEqual(f({ c: { k: [2] } }), ['$.c: not the constant']); assert.deepEqual(f({ u: 'x' }), ['$.u: matches no anyOf branch']); assert.deepEqual(f({ t: 4 }), ['$.t: matches none of its types']);
  assert.deepEqual(f({ q: 1 }), ['$: unexpected key q']);
  assert.deepEqual(checkJson(s, { i: 2 }), ['$: missing s']); assert.deepEqual(checkJson(s, []), ['$: not an object']);
  assert.deepEqual(checkJson(null, 1), ['$: no schema']); assert.deepEqual(checkJson({ type: 'date' }, 1), ['$: unknown type']);
  assert.deepEqual(checkJson({ type: 'string', pattern: '(' }, 'x'), ['$: unreadable pattern']);
  assert.deepEqual(checkJson({ type: 'array' }, ['a', 2]), ['$[1]: not a string']);
  assert.deepEqual(checkJson({ type: 'number' }, Infinity), ['$: not a number']);
  assert.deepEqual(checkJson({ type: 'string', maxLength: 1 }, '😀'), []);
  assert.deepEqual(checkJson({ type: 'number', multipleOf: 0.1 }, 0.3), []); assert.deepEqual(checkJson({ type: 'number', multipleOf: 0.25 }, 1.75), []); assert.deepEqual(checkJson({ type: 'number', multipleOf: 3 }, 10), ['$: not a multiple of 3']); assert.deepEqual(checkJson({ type: 'number', multipleOf: 0.01 }, 0.07), []);
  assert.deepEqual(checkJson({ type: 'object', properties: 5 }, { a: 1 }), ['$: unexpected key a']);
});

test('matchTemplate finds a reading if any exists, and checks every hole', () => {
  const t = '{{ident:1-3}}{{ident:1-3}}={{int:0-9}}';
  assert.equal(matchTemplate(t, 'abcd=3'), true); assert.equal(matchTemplate(t, 'ab=3'), true); assert.equal(matchTemplate(t, 'a=3'), false);
  assert.equal(matchTemplate(t, 'abcdefg=3'), false); assert.equal(matchTemplate(t, 'ab=10'), false); assert.equal(matchTemplate(t, 'ab=3x'), false);
  assert.equal(matchTemplate('x {{idents:0-2}};', 'x ;'), true); assert.equal(matchTemplate('x {{idents:1-2}};', 'x ;'), false);
  assert.equal(matchTemplate('x {{idents:1-2}};', 'x a, b;'), true); assert.equal(matchTemplate('x {{idents:1-2}};', 'x a, b, c;'), false); assert.equal(matchTemplate('x {{idents:1-2}};', 'x a,b;'), false);
  assert.equal(matchTemplate('x {{idents:1-2}};', 'x abcdefg;'), false); assert.equal(matchTemplate('x {{idents:1-2}};', 'x for;'), false);
  assert.equal(matchTemplate('{{int:-3-3}}', '-3'), true); assert.equal(matchTemplate('{{int:-3-3}}', '-0'), false); assert.equal(matchTemplate('{{int:-3-3}}', '-4'), false); assert.equal(matchTemplate('{{int:-3-3}}', '4'), false);
  assert.equal(matchTemplate('{{int:0-3}}', '00'), false); assert.equal(matchTemplate('{{int:0-30}}', '30'), true);
  assert.equal(matchTemplate('{{one:a|bb}}!', 'bb!'), true); assert.equal(matchTemplate('{{one:a|bb}}!', 'b!'), false);
  assert.equal(matchTemplate('{{text:2-3}}.', 'a b.'), true); assert.equal(matchTemplate('{{text:2-3}}.', 'a.'), false); assert.equal(matchTemplate('{{text:2-3}}.', 'aB.'), false); assert.equal(matchTemplate('{{text:2-3}}.', 'abcd.'), false);
  assert.equal(matchTemplate('{{ident:1-8}}', 'if'), false); assert.equal(matchTemplate('{{ident:1-8}}', 'iff'), true); assert.equal(matchTemplate('{{ident:1-8}}', 'a_b'), false); assert.equal(matchTemplate('{{ident:2-8}}', 'a'), false);
  assert.equal(matchTemplate('x {{idents:1-2}};', 'x a;'), true); assert.equal(matchTemplate('x {{idents:2-3}};', 'x a, b;'), true); assert.equal(matchTemplate('{{text:2-3}}.', 'ab.'), true); assert.equal(matchTemplate('{{ident:1-3}}', 'abc'), true);
  assert.equal(matchTemplate('{{ident:1-3}}{{ident:1-3}}{{int:0-9}}', 'abcdef7'), true); assert.equal(matchTemplate('{{ident:1-3}}{{ident:1-3}}{{int:0-9}}', 'abcdefg7'), false); assert.equal(matchTemplate('{{one:a|ab}}{{one:b|bc}}c', 'abc'), true);
  assert.equal(matchTemplate('no holes', 'no holes'), false); assert.equal(matchTemplate('{{ident}}', 5), false);
});

test('parsesAsJs asks the JavaScript engine itself', () => {
  assert.equal(parsesAsJs('function f(a) { var a = 1; return a; }'), true);
  assert.equal(parsesAsJs('function f(a) { const a = 1; return a; }'), false);
  assert.equal(parsesAsJs('function do() {}'), false); assert.equal(parsesAsJs(''), true);
});

test('readDotcube reads a block back, cell by cell', () => {
  const vocab = { clusters: [{ name: 'a', cells: { ground: [1], signal: [2], gate: [3], heart: [4], voice: [5], mirror: [6, 7] } }, { name: 'b', cells: { ground: [0], signal: [0], gate: [0], heart: [0], voice: [0], mirror: [0] } }] };
  const C = cellText, line1 = `a ${C(1)} ${C(2)}|${C(3)} ${C(4)}|${C(5)} ${C(7)}`, line2 = `b ${C(0)} ${C(0)}|${C(0)} ${C(0)}|${C(0)} ${C(0)}`;
  assert.deepEqual(readDotcube(vocab, `${line1}\n${line2}`), []);
  assert.deepEqual(readDotcube(vocab, line1), ['1 clusters, the block has 2']);
  assert.deepEqual(readDotcube(vocab, `${line2}\n${line1}`), ['line 1: not cluster a', 'line 2: not cluster b']);
  assert.deepEqual(readDotcube(vocab, `${line1.replace('|', ' ')}\n${line2}`), ['a: 2 pairs, a cluster has 3']);
  assert.deepEqual(readDotcube(vocab, `${line1.replace(`${C(1)} `, '')}\n${line2}`), ['a: 5 cells, a cluster has 6']);
  assert.deepEqual(readDotcube(vocab, `${line1.replace(C(4), '●●')}\n${line2}`), ['a: cell 4 is not six dots']);
  assert.deepEqual(readDotcube(vocab, `${line1.replace(C(7), C(8))}\n${line2}`), ['a: cell 6 = 8, not allowed there']);
  assert.deepEqual(readDotcube(null, 'x'), ['unreadable vocabulary']); assert.deepEqual(readDotcube(vocab, 3), ['not text']);
});

test('judge: verdicts and findings for every kind, femto-cube\'s oracle included, never a throw', () => {
  const pkg = { kind: 'json', schema: { type: 'object', properties: { name: { type: 'string' }, version: { type: 'string' } }, required: ['name', 'version'] }, oracle: 'package' };
  assert.deepEqual(judge(pkg, '{"name":"ok-pkg","version":"1.2.3"}'), { verdict: 'ACCEPT', findings: [] });
  assert.deepEqual(judge(pkg, '{"name":"Bad","version":"1.2.3"}'), { verdict: 'REJECT', findings: ['oracle:bad-name'] });
  assert.deepEqual(judge(pkg, '{"name":"ok","version":"1.02.3"}'), { verdict: 'REJECT', findings: ['oracle:bad-version'] });
  assert.deepEqual(judge({ ...pkg, oracle: null }, '{"name":"Bad","version":"1.02.3"}'), { verdict: 'ACCEPT', findings: [] });
  assert.deepEqual(judge(pkg, '{"name":"x"'), { verdict: 'REJECT', findings: ['not-json'] });
  assert.deepEqual(judge(pkg, '{"name":"x"}'), { verdict: 'REJECT', findings: ['$: missing version', 'oracle:no-version'] });
  const js = { kind: 'template', template: 'function {{ident:1-4}}() { const {{ident:1-4}} = 1; return 0; }', lang: 'js' };
  assert.equal(judge(js, 'function f() { const g = 1; return 0; }').verdict, 'ACCEPT');
  assert.deepEqual(judge(js, 'function f() { const ab = 1; return 0; }}').findings, ['template-mismatch', 'js-syntax']);
  assert.deepEqual(judge({ ...js, template: 'x = {{ident}};' }, 'x = ab;').findings, []);
  assert.deepEqual(judge({ ...js, template: '{{ident}} {{ident}}' }, 'ab cd').findings, ['js-syntax']);
  assert.deepEqual(judge({ ...js, template: '{{ident}} {{ident}}', lang: 'text' }, 'ab cd').findings, []);
  assert.deepEqual(judge({ kind: 'dotcube', vocab: null }, 'x').findings, ['unreadable vocabulary']);
  assert.deepEqual(judge({ kind: 'yaml' }, 'x'), { verdict: 'REJECT', findings: ['unknown-kind'] });
  for (const [s, t] of [[null, 'x'], [pkg, 5], ['spec', 'x'], [pkg, null]]) assert.deepEqual(judge(s, t), { verdict: 'REJECT', findings: ['malformed-output'] });
  const hostile = { get kind() { throw new Error('no'); } };
  assert.deepEqual(judge(hostile, 'x'), { verdict: 'REJECT', findings: ['judge-error'] });
});

import { checkFunction } from '../src/judge.mjs';
test('checkFunction: a small JavaScript function read back against its vocabulary, with no code of the gate', () => {
  const vocab = { names: ['f', 'isX'], idents: ['a', 'b', 'len'], strings: ['x y', ''], numbers: ['0', '1.5'] };
  const ok = (t) => assert.deepEqual(checkFunction(vocab, t), [], t);
  ok("function isX(a, b) {\n  return typeof a === 'x y' && !b.len;\n}"); ok('function f() {\n  return 0;\n}'); ok("function f(len) {\n  return new a(len, '')[1.5];\n}");
  ok('function f(a) {\n  return void this.a instanceof b in a;\n}'); ok('function f(a, a) {\n  return null || undefined || true || false;\n}');
  assert.deepEqual(checkFunction(vocab, 'function g() {\n  return 0;\n}'), ['name g not in the vocabulary']);
  assert.deepEqual(checkFunction(vocab, 'function f(c) {\n  return 0;\n}'), ['parameter c not in the vocabulary']);
  assert.deepEqual(checkFunction(vocab, 'function f(this) {\n  return 0;\n}'), ['js-syntax', 'parameter this not in the vocabulary']);
  assert.deepEqual(checkFunction({ ...vocab, idents: ['a', 'new'] }, 'function f(new) {\n  return a;\n}'), ['js-syntax', 'parameter new not in the vocabulary']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return c;\n}'), ['word c not in the vocabulary']);
  assert.deepEqual(checkFunction(vocab, "function f(a) {\n  return 'zz';\n}"), ["string 'zz' not in the vocabulary"]);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return 7;\n}'), ['number 7 not in the vocabulary']);
  assert.deepEqual(checkFunction(vocab, "function f(a) {\n  return 'x y;\n}"), ['js-syntax', 'unclosed string']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return a +;\n}'), ['js-syntax']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return "x y";\n}'), ['word x not in the vocabulary', 'word y not in the vocabulary', 'a character the format does not use']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return a\\u0061;\n}'), ['word u0061 not in the vocabulary', 'a character the format does not use']);
  assert.deepEqual(checkFunction(vocab, 'function f(a){return a;}'), ['not-a-single-return-function']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return a;\n}\n'), ['not-a-single-return-function']);
  assert.deepEqual(checkFunction(vocab, 'function f(a) {\n  return a;\n  return b;\n}'), ['not-a-single-return-function']);
  assert.deepEqual(checkFunction(null, 'x'), ['unreadable']); assert.deepEqual(checkFunction(vocab, 5), ['unreadable']);
  assert.deepEqual(checkFunction({ names: 'f', idents: ['a'] }, 'function f(a) {\n  return a;\n}'), ['name f not in the vocabulary']);
  assert.deepEqual(judge({ kind: 'jsfn', vocab }, 'function f() {\n  return 0;\n}'), { verdict: 'ACCEPT', findings: [] });
  assert.deepEqual(judge({ kind: 'jsfn', vocab }, 'function f() {\n  return 9;\n}'), { verdict: 'REJECT', findings: ['number 9 not in the vocabulary'] });
});
