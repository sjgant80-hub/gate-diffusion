import { test } from 'node:test';
import assert from 'node:assert/strict';
import { lex, parseFunction, printFunction, canonicalFunction, functionWords, jsfnVocab, jsfnIR, isIdent, quote, BOUNDS, PRE, OPS, KW } from '../src/jsfn.mjs';
import { compileGrammar, sample, detokenize, tokenize } from '../src/grammar.mjs';
import { parsesAsJs } from '../src/judge.mjs';
import { mulberry32 } from '../vendor/stitch/kernel.mjs';

test('lexing: words, numbers, strings, punctuation; refuses what the format does not hold', () => {
  assert.deepEqual(lex("a.b(1, 'x') >>> 2"), [{ t: 'w', v: 'a' }, { t: 'p', v: '.' }, { t: 'w', v: 'b' }, { t: 'p', v: '(' }, { t: 'n', v: '1' }, { t: 'p', v: ',' }, { t: 's', v: 'x' }, { t: 'p', v: ')' }, { t: 'p', v: '>>>' }, { t: 'n', v: '2' }]);
  assert.deepEqual(lex('"q" === !== <= >= == != && || << >>'), [{ t: 's', v: 'q' }, ...['===', '!==', '<=', '>=', '==', '!=', '&&', '||', '<<', '>>'].map((v) => ({ t: 'p', v }))]);
  assert.deepEqual(lex('$a_1 2.5'), [{ t: 'w', v: '$a_1' }, { t: 'n', v: '2.5' }]);
  for (const bad of ['1x', '2.', "'open", "'a\\'b'", '`t`', '@', "'a\nb'", '1.foo']) assert.equal(lex(bad), null, bad);
  assert.equal(lex(5), null); assert.equal(lex('x'.repeat(4001)), null); assert.deepEqual(lex(''), []); assert.deepEqual(lex(' \n\t'), []);
});

test('parsing and printing: the canonical form keeps every token in order', () => {
  const src = "function isObj(v){return v!=null&&typeof v}";
  assert.equal(canonicalFunction(src), 'function isObj(v) {\n  return v != null && typeof v;\n}');
  assert.equal(canonicalFunction("function isObj(v){return v!==null&&typeof v==='object'}"), null, 'four terms is past the bound');
  assert.equal(canonicalFunction('function f() { return 1; }'), 'function f() {\n  return 1;\n}');
  assert.equal(canonicalFunction('function f(a, b, c) { return new a.b(c, "s")[0].x; }'), null, 'three suffixes is past the bound');
  assert.equal(canonicalFunction('function f(a, b, c) { return new a.b(c, "s"); }'), "function f(a, b, c) {\n  return new a.b(c, 's');\n}");
  assert.equal(canonicalFunction('function f(a) { return !!(a.b || this.c) }'), 'function f(a) {\n  return !!(a.b || this.c);\n}');
  assert.equal(canonicalFunction('function f(a) { return void 0 }'), 'function f(a) {\n  return void 0;\n}');
  assert.equal(canonicalFunction('function f(a) { return -a[\'k\'] in a instanceof b }'), "function f(a) {\n  return -a['k'] in a instanceof b;\n}");
  assert.equal(canonicalFunction('function f(a) { return a(this.x, -1) }'), 'function f(a) {\n  return a(this.x, -1);\n}');
  assert.equal(canonicalFunction('function f(a) { return a[b] }'), 'function f(a) {\n  return a[b];\n}');
  assert.equal(canonicalFunction('function f(a) { return a() }'), 'function f(a) {\n  return a();\n}');
  for (const bad of ['function f(a, b, c, d) { return a; }', 'function f(a) { return a + a + a + a; }', 'function f(a) { return (a + a + a); }', 'function f(a) { return a(1, 2, 3); }',
    'function f(a) { return !!!a; }', 'function f(a) { return a ? b : c; }', 'function f(a) { return a; } x', 'function (a) { return a; }', 'function f(a) { a; }', 'function f(class) { return 1; }',
    'function f(a) { return 1.x; }', 'function f(a) { return a.1; }', 'function f(a) { return a[1 + 2]; }', "function f(a) { return '\\n'; }", 'function f(a) { return (1)(2)(3)(4); }', 'function f(a) { return a(; }',
    'function f(a) { return; }', 'function f(a) { return a ?? b; }', 'function f(a) { return a ** 2; }', 'function f(a) { return new; }', 'function f(a) { return a. ; }', "function f(a) { return 'x'.y; }",
    'function f(a) { return 1(2); }', 'function f(a) { return a[; }', 'function f(a) { return (; }', 'function f(a, ) { return a; }', 'function f(a) { return a(1,); }', 'function f(a) { return a[1.5.2]; }']) {
    const c = canonicalFunction(bad);
    if (bad === "function f(a) { return 'x'.y; }") { assert.equal(c, "function f(a) {\n  return 'x'.y;\n}"); continue; }
    assert.equal(c, null, bad);
  }
  assert.equal(parseFunction(42), null); assert.equal(printFunction(null), null); assert.equal(printFunction({}), null);
  assert.equal(canonicalFunction('function f(a, b, c, d) { return a; }', { params: 4 }), 'function f(a, b, c, d) {\n  return a;\n}', 'bounds can be widened');
  const t = 'function f(x) {\n  return x.length > 0;\n}';
  assert.equal(canonicalFunction(t), t, 'canonical text is a fixed point');
});

test('the words of a function and the vocabulary of a set of them', () => {
  const w = functionWords("function f(a, b) {\n  return a.k(b, this.m) && !c[0] || (d + 'q');\n}");
  assert.deepEqual([w.name, w.params, w.reads, w.members, w.strings, w.numbers], ['f', ['a', 'b'], ['a', 'b', 'c', 'd'], ['k', 'm'], ['q'], ['0']]);
  const w2 = functionWords("function f(a) {\n  return a('z', 2);\n}");
  assert.deepEqual([w2.reads, w2.strings, w2.numbers], [['a'], ['z'], ['2']]);
  assert.equal(functionWords('nope'), null);
  const k = functionWords("function g(x) {\n  return x[y] + x['s'] + x[3];\n}");
  assert.deepEqual([k.reads, k.strings, k.numbers], [['x', 'y', 'x', 'x'], ['s'], ['3']]);
  const v = jsfnVocab(['function b(y) {\n  return y.q;\n}', 'function a(x) {\n  return x + 1;\n}', 'broken', 'function a(x) {\n  return \'s\';\n}']);
  assert.deepEqual(v, { kind: 'js-function', names: ['a', 'b'], idents: ['q', 'x', 'y'], strings: ['s'], numbers: ['1'] });
  assert.deepEqual(jsfnVocab(null), { kind: 'js-function', names: [], idents: [], strings: [], numbers: [] });
  assert.ok(isIdent('$x_9') && !isIdent('9x') && !isIdent('new') && !isIdent('x'.repeat(33)) && isIdent('x'.repeat(32)) && !isIdent(7));
  assert.equal(quote('a b'), "'a b'");
  assert.deepEqual([BOUNDS.params, BOUNDS.terms, BOUNDS.suffixes, BOUNDS.args, BOUNDS.inner], [3, 3, 2, 2, 2]);
  assert.equal(PRE.length, 6); assert.equal(OPS.length, 23); assert.deepEqual(KW, ['this', 'null', 'undefined', 'true', 'false']);
});

test('the gate\'s grammar: every whole it allows is a JavaScript function the engine parses, and real ones read back', () => {
  const vocab = { names: ['f', 'isX'], idents: ['a', 'b', 'len'], strings: ['', 'x y'], numbers: ['0', '1.5'] };
  const c = compileGrammar(jsfnIR(vocab).ir); assert.ok(c.machine, c.error);
  const m = c.machine, rng = mulberry32(3), w = new Float32Array(m.L * m.V).fill(1);
  const seen = new Set();
  for (let k = 0; k < 400; k++) { const t = detokenize(m, sample(m, new Int32Array(m.L).fill(-1), w, rng).grid); seen.add(t); assert.ok(parsesAsJs(t), t); assert.equal(canonicalFunction(t), t, `canonical: ${t}`); }
  assert.ok(seen.size > 390);
  for (const t of ["function isX(a, b) {\n  return typeof a === 'x y' && !b.len;\n}", 'function f() {\n  return 0;\n}', "function f(len) {\n  return new a(len, '')[1.5];\n}", 'function f(a) {\n  return (a + b).len(this.a);\n}']) assert.ok(tokenize(m, t), t);
  for (const t of ['function g() {\n  return 0;\n}', 'function f() {\n  return c;\n}', "function f() {\n  return 'zz';\n}", 'function f() {\n  return 7;\n}']) assert.equal(tokenize(m, t), null, t);
  // no strings and no numbers in the vocabulary: those branches are simply absent
  const bare = compileGrammar(jsfnIR({ names: ['f'], idents: ['a'] }).ir).machine;
  assert.ok(tokenize(bare, 'function f(a) {\n  return a.a(a);\n}')); assert.ok(tokenize(bare, 'function f(a) {\n  return a[a];\n}')); assert.equal(tokenize(bare, 'function f(a) {\n  return a.a(a)[a];\n}'), null); assert.equal(tokenize(bare, 'function f(a) {\n  return 0;\n}'), null); assert.equal(tokenize(bare, "function f(a) {\n  return '';\n}"), null);
  for (let k = 0; k < 100; k++) { const t = detokenize(bare, sample(bare, new Int32Array(bare.L).fill(-1), new Float32Array(bare.L * bare.V).fill(1), rng).grid); assert.ok(parsesAsJs(t), t); }
});

test('the grammar refuses a vocabulary it cannot use, and bad bounds', () => {
  assert.match(jsfnIR({ names: [], idents: ['a'] }).error, /names/); assert.match(jsfnIR({ names: ['f'], idents: [] }).error, /idents/);
  assert.match(jsfnIR({ names: ['new'], idents: ['a'] }).error, /names: "new"/); assert.match(jsfnIR({ names: ['f'], idents: ['1a'] }).error, /idents: "1a"/);
  assert.match(jsfnIR({ names: ['f'], idents: ['a'], strings: ["it's"] }).error, /strings/); assert.match(jsfnIR({ names: ['f'], idents: ['a'], numbers: ['01'] }).error, /numbers/);
  assert.match(jsfnIR({ names: ['f'], idents: ['a'] }, { terms: 0 }).error, /bound terms/); assert.match(jsfnIR({ names: ['f'], idents: ['a'] }, { args: 5 }).error, /bound args/); assert.match(jsfnIR({ names: ['f'], idents: ['a'] }, { inner: 1.5 }).error, /bound inner/);
  assert.match(jsfnIR(null).error, /names/); assert.match(jsfnIR({ names: 'f', idents: ['a'] }).error, /names/);
  assert.ok(jsfnIR({ names: ['f', 'f'], idents: ['a'] }).ir, 'duplicates are folded');
  const one = compileGrammar(jsfnIR({ names: ['f'], idents: ['a'] }, { params: 1, terms: 1, suffixes: 1, args: 1, inner: 1 }).ir).machine;
  assert.ok(tokenize(one, 'function f(a) {\n  return a(a);\n}')); assert.equal(tokenize(one, 'function f(a, a) {\n  return a;\n}'), null); assert.equal(tokenize(one, 'function f(a) {\n  return a + a;\n}'), null);
  assert.equal(tokenize(one, 'function f(a) {\n  return a(a)(a);\n}'), null); assert.equal(tokenize(one, 'function f(a) {\n  return a(a, a);\n}'), null); assert.equal(tokenize(one, 'function f(a) {\n  return (a + a);\n}'), null);
});

test('the edges of the reader and the grammar', () => {
  assert.equal(lex('x'.repeat(4000)).length, 1, 'exactly 4,000 characters is read');
  assert.ok(jsfnIR({ names: ['f'], idents: ['a'] }, { params: 4, terms: 4, suffixes: 4, args: 4, inner: 4 }).ir, 'a bound of 4 is allowed');
  assert.equal(jsfnIR(null).error, 'names: give at least one function name'); assert.equal(jsfnIR('x').error, 'names: give at least one function name');
  assert.equal(jsfnIR({ names: ['f'], idents: [] }).error, 'idents: give at least one identifier');
  assert.equal(jsfnIR({ names: ['f'], idents: ['a'] }, { terms: 0 }).error, 'bound terms must be 1 to 4');
  assert.equal(canonicalFunction('function f(a) { return a b c; }'), null, 'two names side by side are not an operator');
  assert.equal(canonicalFunction('function f(a) { return a ) b; }'), null);
  assert.equal(canonicalFunction('function f(a) { return [a); }'), null, 'only ( opens a parenthesis');
  assert.equal(canonicalFunction('function f(a) { return a(null, true) + (null + undefined); }'), 'function f(a) {\n  return a(null, true) + (null + undefined);\n}');
  const m = compileGrammar(jsfnIR({ names: ['f'], idents: ['a'] }).ir).machine;
  for (const t of ['function f(a) {\n  return a(null, true);\n}', 'function f(a) {\n  return (undefined + false);\n}', 'function f(a) {\n  return a(this.a);\n}', 'function f(a) {\n  return a(this);\n}']) assert.ok(tokenize(m, t), t);
});
