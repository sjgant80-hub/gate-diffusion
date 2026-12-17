import { test } from 'node:test';
import assert from 'node:assert/strict';
import * as S from '../src/schema.mjs';
import { compileGrammar, tokenize, detokenize, accepts } from '../src/grammar.mjs';
import { judge, checkJson } from '../src/judge.mjs';

const machine = (ir) => { const r = compileGrammar(ir); assert.ok(r.machine, r.error); return r.machine; };
const fromSchema = (s) => { const r = S.jsonSchemaToIR(s); assert.ok(r.ir, r.error); return machine(r.ir); };
const fits = (m, text) => tokenize(m, text) !== null;

test('JSON Schema: types, enums, const, required and optional members', () => {
  const s = { type: 'object', properties: { id: { type: 'integer', minimum: -3, maximum: 40 }, on: { type: 'boolean' }, kind: { enum: ['a', 'b', 3, null] }, k: { const: 'x' }, nil: { type: 'null' }, tags: { type: 'array', items: { enum: ['p', 'q'] }, minItems: 1, maxItems: 2 } }, required: ['id', 'kind'] };
  const m = fromSchema(s);
  for (const ok of ['{"id":0,"kind":"a"}', '{"id":-3,"on":true,"kind":3,"k":"x","nil":null,"tags":["p","q"]}', '{"id":40,"kind":null,"tags":["q"]}']) assert.ok(fits(m, ok), ok);
  for (const bad of ['{"kind":"a"}', '{"id":41,"kind":"a"}', '{"id":1,"kind":"c"}', '{"id":1,"kind":"a","tags":[]}', '{"id":1,"kind":"a","tags":["p","p","p"]}', '{"kind":"a","id":1}', '{"id":1,"kind":"a","k":"y"}', '{"id":01,"kind":"a"}']) assert.ok(!fits(m, bad), bad);
  assert.ok(fits(fromSchema({ type: 'object' }), '{}'));
  assert.ok(fits(fromSchema({ type: ['integer', 'boolean'], maximum: 3 }), 'false') && fits(fromSchema({ type: ['integer', 'boolean'], maximum: 3 }), '3'));
  assert.ok(fits(fromSchema({ anyOf: [{ type: 'null' }, { enum: ['z'] }] }), '"z"'));
});

test('JSON Schema: strings — default characters, lengths, and patterns', () => {
  const m = fromSchema({ type: 'string', minLength: 2, maxLength: 3 });
  assert.ok(fits(m, '"ab"') && fits(m, '"a b"') && !fits(m, '"a"') && !fits(m, '"abcd"') && !fits(m, '"a\\"b"'));
  const d = fromSchema({ type: 'string' }); assert.ok(fits(d, '""') && fits(d, '"' + 'x'.repeat(16) + '"') && !fits(d, '"' + 'x'.repeat(17) + '"'));
  const p = fromSchema({ type: 'string', pattern: '^[A-Z]{2}-\\d{2,3}$' });
  assert.ok(fits(p, '"AB-12"') && fits(p, '"ZZ-999"') && !fits(p, '"AB-1"') && !fits(p, '"ab-12"') && !fits(p, '"AB12"'));
  const q = fromSchema({ type: 'string', pattern: '^[a-c]+x?[0-9]*$', maxLength: 4 });
  assert.ok(fits(q, '"abcc"') && fits(q, '"ax"') && fits(q, '"a"') && fits(q, '"ax12"') && !fits(q, '"x"') && !fits(q, '"axx"'));
  const r = fromSchema({ type: 'string', pattern: '^[\\w]{1}[\\-.]{0,1}$' }); assert.ok(fits(r, '"_-"') && fits(r, '"Z."') && fits(r, '"9"') && !fits(r, '"9a"'));
  const lits = fromSchema({ type: 'string', pattern: '^ab{3}$' }); assert.ok(fits(lits, '"abbb"') && !fits(lits, '"abb"'));
  const quoted = fromSchema({ type: 'string', pattern: '^["a]{2}$' }); assert.ok(fits(quoted, '"aa"'));
  for (const bad of ['a+', '^\\$', '^[a\\]$', '^(a|b)$', '^a.b$', '^[^a]$', '^[z-a]$', '^["]$', '^a|b$']) assert.ok(S.jsonSchemaToIR({ type: 'string', pattern: bad }).error, bad);
  assert.ok(S.jsonSchemaToIR({ type: 'string', minLength: 5, maxLength: 3 }).error);
});

test('JSON Schema: numbers with decimals, and what is refused by name', () => {
  const m = fromSchema({ type: 'number', minimum: 1, maximum: 2, multipleOf: 0.25 });
  for (const ok of ['1', '1.25', '1.5', '2']) assert.ok(fits(m, ok), ok);
  for (const bad of ['0.75', '2.25', '1.50', '1.3']) assert.ok(!fits(m, bad), bad);
  const t3 = fromSchema({ type: 'number', minimum: 0, maximum: 1, multipleOf: 0.3 }); for (const ok of ['0', '0.3', '0.6', '0.9']) assert.ok(fits(t3, ok), ok); assert.ok(!fits(t3, '1.2') && !fits(t3, '0.30'));
  const five = fromSchema({ type: 'number', minimum: 3, maximum: 21, multipleOf: 5 }); assert.ok(fits(five, '5') && fits(five, '20') && !fits(five, '0') && !fits(five, '25') && !fits(five, '3'));
  assert.ok(fits(fromSchema({ type: 'number', minimum: -1, maximum: -0.5, multipleOf: 0.5 }), '-0.5'));
  assert.match(S.jsonSchemaToIR({ type: 'number', multipleOf: 1e-7 }).error, /decimal places/);
  assert.match(S.jsonSchemaToIR({ type: 'number', multipleOf: 0.0000001 }).error, /decimal places/);
  assert.ok(S.jsonSchemaToIR({ type: 'number', multipleOf: 0.000001, minimum: 0, maximum: 0.01 }).ir);
  assert.match(S.jsonSchemaToIR({ type: 'number', minimum: 3, maximum: 2 }).error, /no multiple/);
  assert.match(S.jsonSchemaToIR({ type: 'number', minimum: 1.1, maximum: 1.9, multipleOf: 1 }).error, /no multiple/);
  assert.match(S.jsonSchemaToIR({ type: 'number', minimum: 0, maximum: 1000, multipleOf: 0.01 }).error, /100001 possible numbers.*raise multipleOf/);
  assert.ok(fromSchema({ type: 'number', minimum: 0, maximum: 199.99, multipleOf: 0.01 }));
  const dflt = fromSchema({ type: 'number' }); assert.ok(fits(dflt, '99.99') && fits(dflt, '100') && !fits(dflt, '100.01'));
  const ints = fromSchema({ type: 'integer' }); assert.ok(fits(ints, '999') && !fits(ints, '1000') && fits(ints, '0'));
  for (const k of ['oneOf', 'allOf', '$ref', 'uniqueItems', 'patternProperties', 'not', 'if']) assert.match(S.jsonSchemaToIR({ type: 'string', [k]: 1 }).error, new RegExp(k.replace('$', '\\$')));
  assert.ok(S.jsonSchemaToIR({ type: 'array', uniqueItems: false }).ir);
  assert.ok(S.jsonSchemaToIR({ enum: [] }).error); assert.ok(S.jsonSchemaToIR(null).error); assert.ok(S.jsonSchemaToIR({ type: 'date' }).error);
  assert.ok(S.jsonSchemaToIR({ type: 'object', properties: { a: { type: 'null' } }, required: ['b'] }).error);
  const arr = fromSchema({ type: 'array' }); assert.ok(fits(arr, '[]') && fits(arr, '["a","b","c","d"]') && !fits(arr, '["a","b","c","d","e"]'));
  const arr2 = fromSchema({ type: 'array', items: { type: 'boolean' }, minItems: 6 }); assert.ok(fits(arr2, '[true,true,true,true,true,false]'));
});

test('canonical writes values in the schema\'s key order with no spaces', () => {
  const s = { type: 'object', properties: { a: { type: 'integer' }, b: { type: 'object', properties: { x: { type: 'boolean' }, y: { type: 'null' } } }, c: { type: 'array', items: { type: 'object', properties: { p: { type: 'integer' }, q: { type: 'integer' } } } } } };
  assert.equal(S.canonical(s, { c: [{ q: 2, p: 1 }], b: { y: null, x: true }, a: 1 }), '{"a":1,"b":{"x":true,"y":null},"c":[{"p":1,"q":2}]}');
  assert.equal(S.canonical(s, { z: 1, a: 2 }), '{"a":2,"z":1}');
  assert.equal(S.canonical({ anyOf: [] }, [3, 1]), '[3,1]'); assert.equal(S.canonical(null, 5), '5');
  const cyc = {}; cyc.self = cyc; assert.equal(S.canonical({}, cyc), null);
});

test('inferSchema reads a schema off examples that every example fits', () => {
  const ex = [{ name: 'alpha one', n: 3, ok: true, t: 'red', f: 1.5, tags: ['x'] }, { name: 'beta', n: 12, ok: false, t: 'red', f: 2.25 }, { name: 'gamma two', n: 7, ok: true, t: 'blue', f: 3, tags: [] }, { name: 'zz', n: 7, ok: true, t: 'blue', f: 1, tags: ['x', 'y'], z: null }];
  const s = S.inferSchema(ex);
  assert.deepEqual(s.required, ['name', 'n', 'ok', 't', 'f']);
  assert.deepEqual(s.properties.n, { type: 'integer', minimum: 3, maximum: 12 });
  assert.deepEqual(s.properties.t, { type: 'string', enum: ['blue', 'red'] });
  assert.deepEqual(s.properties.f, { type: 'number', minimum: 1, maximum: 3, multipleOf: 0.01 });
  assert.equal(s.properties.name.minLength, 2); assert.equal(s.properties.name.maxLength, 9); assert.match(s.properties.name.pattern, /^\^\[ /);
  assert.deepEqual(s.properties.tags, { type: 'array', items: { type: 'string', pattern: '^[xy]{1,1}$', minLength: 1, maxLength: 1 }, minItems: 0, maxItems: 2 });
  assert.deepEqual(s.properties.z, { type: 'null' });
  const m = fromSchema(s);
  for (const e of ex) assert.ok(fits(m, S.canonical(s, e)), JSON.stringify(e));
  assert.deepEqual(S.inferSchema([1, 'a']).anyOf.map((x) => x.type), ['integer', 'string']);
  assert.deepEqual(S.inferSchema([1, 2]), { type: 'integer', minimum: 1, maximum: 2 });
  assert.deepEqual(S.inferSchema([0.5, 2]), { type: 'number', minimum: 0.5, maximum: 2, multipleOf: 0.1 });
  assert.deepEqual(S.inferSchema([2.0, 3]), { type: 'integer', minimum: 2, maximum: 3 });
  assert.deepEqual(S.inferSchema([1.123456, 3]).multipleOf, 0.0001);
  assert.deepEqual(S.inferSchema([]), { type: 'object', properties: {} });
  assert.deepEqual(S.inferSchema(null), { type: 'object', properties: {} });
  assert.deepEqual(S.inferSchema([true]), { type: 'boolean' }); assert.deepEqual(S.inferSchema([null, null]), { type: 'null' });
  assert.deepEqual(S.inferSchema([() => 1]), { type: 'string' });
  const few = S.inferSchema(['a', 'b']); assert.ok(few.pattern, 'two distinct values seen once each are not an enum');
  const odd = S.inferSchema(['a]b', 'c-d', 'e\\f', 'x^y', 'é!']); assert.ok(fits(fromSchema(odd), '"a]b"') && fits(fromSchema(odd), '"c-d"') && fits(fromSchema(odd), '"x^y"'));
  const many = Array.from({ length: 40 }, (_, i) => `v${i % 13}`); assert.ok(S.inferSchema(many).pattern, '13 distinct is past the enum limit');
  const twelve = Array.from({ length: 40 }, (_, i) => `v${i % 12}`); assert.equal(S.inferSchema(twelve).enum.length, 12);
});

test('templates: holes become the grammar, and the judge agrees', () => {
  const tpl = 'fn {{ident:2-4}}({{idents:0-2}}) = {{int:-5-20}} {{one:+|-}} {{text:1-3}};';
  const r = S.templateToIR(tpl), m = machine(r.ir), spec = { kind: 'template', template: tpl, lang: 'text' };
  for (const ok of ['fn ab() = 0 + a;', 'fn abCd(x, yZ9) = -5 - a b;', 'fn ab(q) = 20 + zzz;']) { assert.ok(fits(m, ok), ok); assert.equal(judge(spec, ok).verdict, 'ACCEPT', ok); }
  for (const bad of ['fn a() = 0 + a;', 'fn do() = 0 + a;', 'fn ab() = 21 + a;', 'fn ab() = 05 + a;', 'fn ab() = 0 * a;', 'fn ab(a, b, c) = 0 + a;', 'fn Ab() = 0 + a;', 'fn ab() = 0 + abcd;', 'fn ab() = -0 + a;', 'fn ab(if) = 0 + a;', 'fn ab() = 0 + A;', 'fn ab() = 0 + ;']) { assert.ok(!fits(m, bad), bad); assert.equal(judge(spec, bad).verdict, 'REJECT', bad); }
  assert.deepEqual(S.parseTemplate('a{{ident}}b{{text}}{{idents}}').map((p) => p.hole ? [p.hole.type, p.hole.min, p.hole.max] : p.lit), ['a', ['ident', 1, 8], 'b', ['text', 1, 12], ['idents', 1, 3]]);
  for (const bad of ['no holes', '{{ident:0-3}}', '{{ident:5-2}}', '{{int:9}}', '{{int:5-1}}', '{{one:}}', '{{one:a||b}}', '{{what}}', '{{ident:x}}']) assert.ok(S.templateToIR(bad).error, bad);
  assert.ok(S.RESERVED.includes('return') && S.RESERVED.includes('undefined'));
});

test('Konomi dot-cube: cells are six dots, each cell limited to its role\'s values', () => {
  assert.equal(S.cellText(42), '●○●○●○'); assert.equal(S.cellText(1), '○○○○○●'); assert.equal(S.cellText(63), '●●●●●●');
  assert.equal(S.cellValue('●○●○●○'), 42); assert.equal(S.cellValue('○○○○○○'), 0); assert.equal(S.cellValue('●○●'), -1); assert.equal(S.cellValue(7), -1);
  for (let v = 0; v < 64; v++) assert.equal(S.cellValue(S.cellText(v)), v);
  const vocab = { names: { process: 42, verify: 1 }, clusters: [{ name: 'sender', cells: { ground: [32, 'process'], signal: [16], gate: [8], heart: [4], voice: [2], mirror: ['verify', 0] } }, { name: 'routing', cells: { ground: [0], signal: [0], gate: [0], heart: [0], voice: [0], mirror: [63] } }] };
  const m = machine(S.dotcubeToIR(vocab).ir), C = S.cellText;
  const good = `sender ${C(42)} ${C(16)}|${C(8)} ${C(4)}|${C(2)} ${C(1)}\nrouting ${C(0)} ${C(0)}|${C(0)} ${C(0)}|${C(0)} ${C(63)}`;
  assert.ok(fits(m, good)); assert.equal(judge({ kind: 'dotcube', vocab }, good).verdict, 'ACCEPT');
  const bad = good.replace(C(16), C(17)); assert.ok(!fits(m, bad)); assert.deepEqual(judge({ kind: 'dotcube', vocab }, bad).findings, ['sender: cell 2 = 17, not allowed there']);
  assert.deepEqual(S.dotcubeCells(vocab)[0].cells[0], [32, 42]);
  for (const v of [null, { clusters: [] }, { clusters: Array(7).fill(vocab.clusters[0]) }, { clusters: [{ name: 'Bad', cells: {} }] }, { clusters: [{ name: 'ok', cells: { ground: [] } }] }, { clusters: [{ name: 'ok', cells: { ...vocab.clusters[1].cells, signal: [64] } }] }, { clusters: [{ name: 'ok', cells: { ...vocab.clusters[1].cells, signal: ['nameless'] } }] }]) assert.ok(S.dotcubeToIR(v).error);
  assert.deepEqual(S.RINGS, ['ground', 'signal', 'gate', 'heart', 'voice', 'mirror']);
});

test('splitExamples and buildSpec read a stranger\'s input, refusing what does not fit', () => {
  assert.deepEqual(S.splitExamples('json', '[{"a":1},{"a":2}]').map((e) => e.value), [{ a: 1 }, { a: 2 }]);
  assert.deepEqual(S.splitExamples('json', '{"a":1}\r\n\n x \n{"a":2}').map((e) => e.value ?? e.bad), [{ a: 1 }, 'x', { a: 2 }]);
  assert.deepEqual(S.splitExamples('json', '[1, ').map((e) => e.bad), ['[1,']);
  assert.deepEqual(S.splitExamples('json', ''), []); assert.deepEqual(S.splitExamples('json', null), []);
  assert.deepEqual(S.splitExamples('template', 'a b\n---\nc\nd\n---\n').map((e) => e.text), ['a b', 'c\nd']);
  assert.deepEqual(S.splitExamples('template', 'one\ntwo', '{{ident}}').map((e) => e.text), ['one', 'two']);
  assert.deepEqual(S.splitExamples('template', 'one\ntwo', '{{ident}}\n{{ident}}').map((e) => e.text), ['one\ntwo']);
  assert.deepEqual(S.splitExamples('dotcube', 'a\nb\n\n c').map((e) => e.text), ['a\nb', 'c']);
  const b = S.buildSpec({ kind: 'json', source: '', examples: '{"k":"x","n":1}\n{"k":"x","n":5}\n{"k":"y"}\nnope' });
  assert.equal(b.grids.length, 3); assert.deepEqual(b.rejected, [{ n: 4, why: 'not JSON' }]); assert.deepEqual(b.schema.required, ['k']);
  const b2 = S.buildSpec({ kind: 'json', source: '{"type":"object","properties":{"n":{"type":"integer","maximum":3}},"required":["n"]}', examples: '{"n":2}\n{"n":9}' });
  assert.equal(b2.grids.length, 1); assert.deepEqual(b2.rejected, [{ n: 2, why: 'does not fit the schema' }]); assert.equal(b2.texts[0], '{"n":2}');
  assert.equal(detokenize(b2.machine, b2.grids[0]), '{"n":2}'); assert.ok(accepts(b2.machine, b2.grids[0]));
  const cyc = S.buildSpec({ kind: 'json', source: '{"type":"object"}', examples: '' }); assert.deepEqual(cyc.grids, []);
  assert.match(S.buildSpec({ kind: 'json', source: '{nope', examples: '' }).error, /not valid JSON/);
  assert.match(S.buildSpec({ kind: 'json', source: '{"type":"date"}', examples: '' }).error, /give a type/);
  const t = S.buildSpec({ kind: 'template', source: 'const {{ident}} = 1;', examples: 'const ab = 1;\nconst if = 1;' });
  assert.equal(t.spec.lang, 'js'); assert.equal(t.grids.length, 1); assert.equal(S.buildSpec({ kind: 'template', source: 'x {{ident}}', examples: '' }).spec.lang, 'text');
  assert.equal(S.buildSpec({ kind: 'template', source: 'x {{ident}}', examples: '', lang: 'js' }).spec.lang, 'js');
  assert.ok(S.buildSpec({ kind: 'template', source: 'nothing', examples: '' }).error);
  assert.match(S.buildSpec({ kind: 'dotcube', source: '{', examples: '' }).error, /not valid JSON/);
  assert.ok(S.buildSpec({ kind: 'dotcube', source: { clusters: [] }, examples: '' }).error);
  assert.ok(S.buildSpec({ kind: 'dotcube', source: { clusters: [{ name: 'a', cells: { ground: [1], signal: [1], gate: [1], heart: [1], voice: [1], mirror: [1] } }] }, examples: '' }).machine);
  assert.match(S.buildSpec({ kind: 'yaml' }).error, /kind must be/); assert.ok(S.buildSpec(null).error);
  assert.match(S.buildSpec({ kind: 'json', source: '{"type":"integer","minimum":0,"maximum":1e300}', examples: '' }).error, /number range|limit/);
  const pkg = S.buildSpec({ kind: 'json', source: '{"type":"object"}', examples: '', oracle: 'package' }); assert.equal(pkg.spec.oracle, 'package');
});

test('every grammar the schema reader writes is never looser than the schema (checked by the judge\'s walker)', () => {
  const s = { type: 'object', properties: { a: { type: 'string', pattern: '^[ab]{1,2}$' }, n: { type: 'number', minimum: 0, maximum: 1, multipleOf: 0.5 }, l: { type: 'array', items: { type: 'integer', minimum: 0, maximum: 2 }, maxItems: 2 } }, required: ['a'] };
  const m = fromSchema(s), all = [];
  const go = (st, i, p) => { if (i === m.L) { if (m.final[st]) all.push(p.slice()); return; } for (let e = m.off[st]; e < m.off[st + 1]; e++) { p.push(m.etok[e]); go(m.eto[e], i + 1, p); p.pop(); } };
  go(m.start, 0, []);
  assert.ok(all.length > 100);
  for (const g of all) assert.deepEqual(checkJson(s, JSON.parse(detokenize(m, g))), []);
});

test('edges the mutation gate asked about: bounds, messages, classes, shapes', () => {
  // multipleOf 0 or negative falls back to the default 0.01 step
  for (const mo of [0, -1]) { const m = fromSchema({ type: 'number', minimum: 0, maximum: 1, multipleOf: mo }); assert.ok(fits(m, '0.01') && fits(m, '0.5') && fits(m, '1')); }
  assert.ok(fits(fromSchema({ type: 'number', minimum: 1, maximum: 1, multipleOf: 1 }), '1'), 'a single number is a range');
  assert.ok(S.jsonSchemaToIR({ type: 'number', minimum: 0, maximum: 19999, multipleOf: 1 }).ir, 'exactly 20,000 numbers is inside the limit');
  assert.equal(S.jsonSchemaToIR({ type: 'number', minimum: 0, maximum: 20000, multipleOf: 1 }).error, '$: 20001 possible numbers; narrow minimum/maximum or raise multipleOf (limit 20,000)');
  // templates: equal bounds are ranges, not errors
  assert.deepEqual(S.parseTemplate('{{ident:3-3}}')[0].hole, { type: 'ident', min: 3, max: 3 }); assert.deepEqual(S.parseTemplate('{{int:5-5}}')[0].hole, { type: 'int', min: 5, max: 5 });
  assert.equal(S.templateToIR('{{ident:5-2}}').error, 'hole range "5-2" must read like 1-8'); assert.equal(S.templateToIR('{{what}}').error, 'unknown hole {{what}}: use ident, idents, int, one or text');
  assert.equal(S.templateToIR('{{int:9-1}}').error, '{{int:9-1}} must read like int:0-99');
  // pattern classes
  const pa = (p, ok, bad) => { const m = fromSchema({ type: 'string', pattern: p }); for (const x of ok) assert.ok(fits(m, `"${x}"`), `${p} ${x}`); for (const x of bad) assert.ok(!fits(m, `"${x}"`), `${p} not ${x}`); };
  pa('^[a-a]$', ['a'], ['b']); pa('^[axz]$', ['a', 'x', 'z'], ['m']); pa('^[ab-]$', ['-', 'b'], ['c']); pa('^[a][b]$', ['ab'], ['a', 'ba']); pa('^[\\]a]$', [']', 'a'], ['b']);
  assert.equal(S.jsonSchemaToIR({ type: 'string', pattern: '^[ab$' }).error, 'pattern ^[ab$: unsupported class');
  assert.equal(S.jsonSchemaToIR({ type: 'string', pattern: 'a$' }).error, 'pattern a$: anchor it with ^…$'); assert.equal(S.jsonSchemaToIR({ type: 'string', pattern: '^a' }).error, 'pattern ^a: anchor it with ^…$');
  assert.throws(() => S.patternToIR('^[z-a]$', 3), /bad range/);
  // canonical keeps values whose shape does not match the schema as they are
  assert.equal(S.canonical({ type: 'object', properties: { a: {} } }, [1, 2]), '[1,2]'); assert.equal(S.canonical({ type: 'object' }, { b: 1 }), '{"b":1}');
  assert.equal(S.canonical({ type: 'array', items: {} }, 'str'), '"str"'); assert.equal(S.canonical({ type: 'array' }, [2, 1]), '[2,1]');
  // inferred patterns hold only what JSON writes as itself
  const odd = S.inferSchema(['a"b', 'c\\d', 'e\u007ff', 'g\nh', 'ijk', 'lmn']);
  assert.ok(!odd.pattern.includes('"') && !odd.pattern.includes('\u007f') && !odd.pattern.includes('\n') && !odd.pattern.includes('\\\\'), odd.pattern);
  // exact messages from every reader
  assert.equal(S.jsonSchemaToIR({ type: 'date' }).error, '$: give a type (string, integer, number, boolean, null, array, object) or an enum');
  const C = { ground: [1], signal: [1], gate: [1], heart: [1], voice: [1], mirror: [1] };
  assert.equal(S.dotcubeToIR(null).error, 'a dot-cube vocabulary needs 1 to 6 clusters'); assert.equal(S.dotcubeToIR({ clusters: 'x' }).error, 'a dot-cube vocabulary needs 1 to 6 clusters');
  assert.equal(S.dotcubeToIR('x').error, 'a dot-cube vocabulary needs 1 to 6 clusters');
  assert.ok(S.dotcubeToIR({ clusters: Array.from({ length: 6 }, (_, i) => ({ name: 'c' + i, cells: C })) }).ir, 'six clusters is a block');
  assert.equal(S.dotcubeToIR({ clusters: [{ name: 5, cells: C }] }).error, 'cluster 1: a short lowercase name'); assert.equal(S.dotcubeToIR({ clusters: [{ name: 'ok', cells: C }, 'x'] }).error, 'cluster 2: a short lowercase name');
  assert.equal(S.dotcubeToIR({ clusters: [{ name: 'Bad', cells: C }] }).error, 'cluster 1: a short lowercase name');
  assert.equal(S.dotcubeToIR({ clusters: [{ name: ['ok'], cells: C }] }).error, 'cluster 1: a short lowercase name', 'a name must be a string, not something that prints as one');
  assert.ok(S.dotcubeToIR({ clusters: [{ name: 'a234567890123456', cells: C }] }).ir); assert.ok(S.dotcubeToIR({ clusters: [{ name: 'a2345678901234567', cells: C }] }).error);
  assert.equal(S.dotcubeToIR({ clusters: [{ name: 'ok', cells: { ...C, signal: undefined } }] }).error, 'cluster ok: cell signal needs its allowed values');
  assert.equal(S.dotcubeToIR({ clusters: [{ name: 'ok', cells: { ...C, signal: [] } }] }).error, 'cluster ok: cell signal needs its allowed values');
  assert.equal(S.buildSpec({ get kind() { throw new Error('boom'); } }).error, 'boom');
  assert.equal(S.buildSpec({ get kind() { throw 'plain'; } }).error, 'plain');
});

test('jsfn: small JavaScript functions, with a vocabulary or with one read off the examples', () => {
  const ex = "function f(a) { return a + 1; }\n\nfunction g(b){return b.len}\n\nnot a function\n\nfunction h(a, b, c, d) { return a; }";
  const b = S.buildSpec({ kind: 'jsfn', source: '', examples: ex });
  assert.ok(!b.error, b.error);
  assert.deepEqual(b.spec, { kind: 'jsfn', vocab: { kind: 'js-function', names: ['f', 'g'], idents: ['a', 'b', 'len'], strings: [], numbers: ['1'] } });
  assert.deepEqual(b.texts, ['function f(a) {\n  return a + 1;\n}', 'function g(b) {\n  return b.len;\n}']);
  assert.deepEqual(b.rejected, [{ n: 3, why: 'unreadable' }, { n: 4, why: 'unreadable' }]);
  for (const t of b.texts) assert.equal(judge(b.spec, t).verdict, 'ACCEPT');
  const given = S.buildSpec({ kind: 'jsfn', source: JSON.stringify({ names: ['f'], idents: ['a'], numbers: ['1'] }), examples: ex });
  assert.equal(given.grids.length, 1); assert.deepEqual(given.rejected.map((r) => r.why), ['does not fit the schema', 'unreadable', 'unreadable']);
  assert.deepEqual(S.buildSpec({ kind: 'jsfn', source: '{nope', examples: ex }), { error: 'the vocabulary is not valid JSON' });
  assert.match(S.buildSpec({ kind: 'jsfn', source: '{"names":[],"idents":["a"]}', examples: '' }).error, /names/);
  assert.match(S.buildSpec({ kind: 'jsfn', source: '', examples: '' }).error, /names/);
  const obj = S.buildSpec({ kind: 'jsfn', source: { names: ['f'], idents: ['a'] }, examples: 'function f(a) {\n  return a;\n}' });
  assert.equal(obj.grids.length, 1, 'a vocabulary given as an object');
  assert.deepEqual(S.splitExamples('jsfn', 'a\n\n b \n \nc'), [{ text: 'a' }, { text: 'b' }, { text: 'c' }]);
  assert.match(S.buildSpec({ kind: 'nope' }).error, /json, template, dotcube or jsfn/);
});
