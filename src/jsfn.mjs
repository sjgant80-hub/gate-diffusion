// jsfn.mjs — small JavaScript functions as a schema kind. A real single-return function
//     function name(a, b) {
//       return <expression>;
//     }
// is read into a small tree, written back the one canonical way (spacing only changes; every token keeps its order), and
// its words become a VOCABULARY: function names, identifiers, string literals, numbers. The gate's grammar (jsfnIR) is a
// bounded expression grammar in which every identifier, string and number is ONE token, so a model copies a parameter name
// into the body in one cell, not letter by letter. Every whole the grammar allows parses as JavaScript (src/judge.mjs checks
// that with the JavaScript engine itself, and shares no code with this file).
//   lex(text) / parseFunction(text) → tree or null     printFunction(tree) → canonical text
//   canonicalFunction(text) → canonical text or null    jsfnVocab(trees) → { names, idents, strings, numbers }
//   jsfnIR(vocab, bounds) → the gate's grammar           functionWords(text) → { name, params, reads, members, strings, numbers }
// Pure and total: bad input returns null and never throws.
import { lit, seq, alt, opt, rep, oneOf } from './grammar.mjs';

export const BOUNDS = Object.freeze({ params: 3, terms: 3, suffixes: 2, args: 2, inner: 2 });
export const PRE = Object.freeze(['!', '!!', 'typeof ', '-', 'void ', 'new ']);
export const OPS = Object.freeze(['===', '!==', '==', '!=', '&&', '||', '+', '-', '*', '/', '%', '<', '>', '<=', '>=', 'instanceof', 'in', '&', '|', '^', '<<', '>>', '>>>']);
export const KW = Object.freeze(['this', 'null', 'undefined', 'true', 'false']);
const RESERVED = new Set(['await', 'break', 'case', 'catch', 'class', 'const', 'continue', 'debugger', 'default', 'delete', 'do', 'else', 'enum', 'export', 'extends', 'false', 'finally', 'for', 'function', 'if', 'implements', 'import', 'in', 'instanceof', 'interface', 'let', 'new', 'null', 'package', 'private', 'protected', 'public', 'return', 'static', 'super', 'switch', 'this', 'throw', 'true', 'try', 'typeof', 'var', 'void', 'while', 'with', 'yield', 'arguments', 'eval', 'undefined', 'NaN', 'Infinity']);
const IDENT = /^[A-Za-z_$][\w$]*$/;
export const isIdent = (w) => typeof w === 'string' && IDENT.test(w) && w.length <= 32 && !RESERVED.has(w);
const STR_OK = /^[\x20-\x7e]{0,24}$/;
export const quote = (s) => `'${s}'`;
const strOk = (s) => typeof s === 'string' && STR_OK.test(s) && !/['"\\`]/.test(s);
const numOk = (s) => typeof s === 'string' && /^(0|[1-9]\d{0,8})(\.\d{1,4})?$/.test(s);

// ---- lexing: identifiers, numbers, quoted strings (no escapes), punctuation, operators --------------------------------------
const PUNCT = ['>>>', '===', '!==', '<<', '>>', '<=', '>=', '==', '!=', '&&', '||', '(', ')', '[', ']', '.', ',', ';', '{', '}', '+', '-', '*', '/', '%', '<', '>', '!', '&', '|', '^'];
export function lex(text) {
  if (typeof text !== 'string' || text.length > 4000) return null;
  const out = []; let i = 0;
  while (i < text.length) {
    const c = text[i];
    if (/\s/.test(c)) { i++; continue; }
    if (/[A-Za-z_$]/.test(c)) { let j = i + 1; while (j < text.length && /[\w$]/.test(text[j])) j++; out.push({ t: 'w', v: text.slice(i, j) }); i = j; continue; }
    if (/[0-9]/.test(c)) { const m = text.slice(i).match(/^\d+(\.\d+)?/); if (/[\w$.]/.test(text[i + m[0].length] || '')) return null; out.push({ t: 'n', v: m[0] }); i += m[0].length; continue; }
    if (c === "'" || c === '"') { const j = text.indexOf(c, i + 1); if (j < 0) return null; const s = text.slice(i + 1, j); if (/[\\\n]/.test(s)) return null; out.push({ t: 's', v: s }); i = j + 1; continue; }
    const p = PUNCT.find((x) => text.startsWith(x, i)); if (!p) return null;
    out.push({ t: 'p', v: p }); i += p.length;
  }
  return out;
}

// ---- parsing into the bounded tree ------------------------------------------------------------------------------------------
function parser(toks, B) {
  let k = 0;
  const peek = (o = 0) => toks[k + o], is = (t, v, o = 0) => { const x = peek(o); return !!x && x.t === t && (v === undefined || x.v === v); };
  const need = (t, v) => { if (!is(t, v)) throw 0; return toks[k++]; };
  const pre = () => {
    if (is('p', '!') && is('p', '!', 1)) { if (is('p', '!', 2)) throw 0; k += 2; return '!!'; }
    if (is('p', '!')) { k++; return '!'; }
    if (is('p', '-')) { k++; return '-'; }
    for (const w of ['typeof', 'void', 'new']) if (is('w', w)) { k++; return w + ' '; }
    return null;
  };
  const ident = () => { const x = need('w'); if (!isIdent(x.v)) throw 0; return x.v; };
  const op = () => { const x = peek(); if (x && ((x.t === 'p' && OPS.includes(x.v)) || (x.t === 'w' && (x.v === 'in' || x.v === 'instanceof')))) { k++; return x.v; } return null; };
  // iterm: PRE? (ident ('.' ident)? | this ('.' ident)? | str | num | keyword)
  const iterm = () => {
    const p = pre(), x = peek(); if (!x) throw 0;
    if (x.t === 's') { if (!strOk(x.v)) throw 0; k++; return { pre: p, a: { k: 's', v: x.v } }; }
    if (x.t === 'n') { if (!numOk(x.v)) throw 0; k++; return { pre: p, a: { k: 'n', v: x.v } }; }
    if (x.t === 'w' && KW.includes(x.v)) { k++; const a = { k: 'k', v: x.v }; if (x.v === 'this' && is('p', '.')) { k++; return { pre: p, a, mem: ident() }; } return { pre: p, a }; }
    const v = ident(); if (is('p', '.')) { k++; return { pre: p, a: { k: 'i', v }, mem: ident() }; }
    return { pre: p, a: { k: 'i', v } };
  };
  const inner = () => { const ts = [iterm()], ops = []; let o; while ((o = op())) { ops.push(o); ts.push(iterm()); } if (ts.length > B.inner) throw 0; return { ts, ops }; };
  const term = () => {
    const p = pre(), x = peek(); if (!x) throw 0;
    if (x.t === 'n') { if (!numOk(x.v)) throw 0; k++; return { pre: p, a: { k: 'n', v: x.v }, suf: [] }; }
    let a;
    if (x.t === 's') { if (!strOk(x.v)) throw 0; k++; a = { k: 's', v: x.v }; }
    else if (x.t === 'w' && KW.includes(x.v)) { k++; a = { k: 'k', v: x.v }; }
    else if (x.t === 'p' && x.v === '(') { k++; a = { k: '(', e: inner() }; need('p', ')'); }
    else a = { k: 'i', v: ident() };
    const suf = [];
    for (;;) {
      if (is('p', '.')) { k++; suf.push({ k: '.', v: ident() }); }
      else if (is('p', '(')) { k++; const args = []; if (!is('p', ')')) { args.push(iterm()); while (is('p', ',')) { k++; args.push(iterm()); } } need('p', ')'); if (args.length > B.args) throw 0; suf.push({ k: '()', args }); }
      else if (is('p', '[')) { k++; const y = peek(); if (!y) throw 0; let key; if (y.t === 's' && strOk(y.v)) key = { k: 's', v: y.v }; else if (y.t === 'n' && numOk(y.v)) key = { k: 'n', v: y.v }; else key = { k: 'i', v: ident() }; if (key.k !== 'i') k++; need('p', ']'); suf.push({ k: '[]', key }); }
      else break;
    }
    if (suf.length > B.suffixes) throw 0;
    return { pre: p, a, suf };
  };
  const expr = () => { const ts = [term()], ops = []; let o; while ((o = op())) { ops.push(o); ts.push(term()); } if (ts.length > B.terms) throw 0; return { ts, ops }; };
  const fn = () => {
    need('w', 'function'); const name = ident(); need('p', '(');
    const params = []; if (!is('p', ')')) { params.push(ident()); while (is('p', ',')) { k++; params.push(ident()); } }
    need('p', ')'); if (params.length > B.params) throw 0;
    need('p', '{'); need('w', 'return'); const e = expr(); if (is('p', ';')) k++; need('p', '}');
    if (k !== toks.length) throw 0;
    return { name, params, e };
  };
  return fn;
}
export function parseFunction(text, bounds = BOUNDS) {
  const toks = lex(text); if (!toks) return null;
  try { return parser(toks, { ...BOUNDS, ...bounds })(); } catch { return null; }
}

// ---- printing: the one canonical way ----------------------------------------------------------------------------------------
const pAtom = (a) => (a.k === 's' ? quote(a.v) : a.k === '(' ? `(${pInner(a.e)})` : a.v);
const pIterm = (t) => (t.pre || '') + pAtom(t.a) + (t.mem ? '.' + t.mem : '');
const pInner = (e) => e.ts.map((t, i) => (i ? ` ${e.ops[i - 1]} ` : '') + pIterm(t)).join('');
const pSuf = (s) => (s.k === '.' ? '.' + s.v : s.k === '()' ? `(${s.args.map(pIterm).join(', ')})` : `[${pAtom(s.key)}]`);
const pTerm = (t) => (t.pre || '') + pAtom(t.a) + t.suf.map(pSuf).join('');
const pExpr = (e) => e.ts.map((t, i) => (i ? ` ${e.ops[i - 1]} ` : '') + pTerm(t)).join('');
export function printFunction(f) {
  try { return `function ${f.name}(${f.params.join(', ')}) {\n  return ${pExpr(f.e)};\n}`; } catch { return null; }
}
export function canonicalFunction(text, bounds) { const f = parseFunction(text, bounds); return f ? printFunction(f) : null; }

// ---- the words of a function --------------------------------------------------------------------------------------------------
// reads: identifiers read as values (not after a dot); members: names after a dot
export function functionWords(text) {
  const f = parseFunction(text); if (!f) return null;
  const reads = [], members = [], strings = [], numbers = [];
  const atom = (a) => { if (a.k === 'i') reads.push(a.v); else if (a.k === 's') strings.push(a.v); else if (a.k === 'n') numbers.push(a.v); else if (a.k === '(') a.e.ts.forEach(it); };
  const it = (t) => { atom(t.a); if (t.mem) members.push(t.mem); };
  for (const t of f.e.ts) { atom(t.a); for (const s of t.suf) { if (s.k === '.') members.push(s.v); else if (s.k === '()') s.args.forEach(it); else atom(s.key); } }
  return { name: f.name, params: f.params, reads, members, strings, numbers, tree: f };
}
/** jsfnVocab(texts) → the vocabulary their functions use (sorted, distinct) */
export function jsfnVocab(texts) {
  const names = new Set(), idents = new Set(), strings = new Set(), numbers = new Set();
  for (const t of Array.isArray(texts) ? texts : []) {
    const w = functionWords(t); if (!w) continue;
    names.add(w.name); for (const x of [...w.params, ...w.reads, ...w.members]) idents.add(x);
    for (const s of w.strings) strings.add(s); for (const n of w.numbers) numbers.add(n);
  }
  const s = (x) => [...x].sort();
  return { kind: 'js-function', names: s(names), idents: s(idents), strings: s(strings), numbers: s(numbers) };
}

// ---- the gate's grammar -------------------------------------------------------------------------------------------------------
/** jsfnIR(vocab, bounds) → { ir } or { error } */
export function jsfnIR(vocab, bounds = BOUNDS) {
  try {
    const B = { ...BOUNDS, ...bounds };
    for (const k of Object.keys(B)) if (!Number.isInteger(B[k]) || B[k] < 1 || B[k] > 4) throw new Error(`bound ${k} must be 1 to 4`);
    const v = vocab && typeof vocab === 'object' ? vocab : {};
    const list = (k, ok) => { const a = Array.isArray(v[k]) ? [...new Set(v[k].map(String))] : []; const bad = a.find((x) => !ok(x)); if (bad !== undefined) throw new Error(`${k}: "${bad}" cannot be used`); return a; };
    const names = list('names', isIdent), idents = list('idents', isIdent), strings = list('strings', strOk), numbers = list('numbers', numOk);
    if (!names.length) throw new Error('names: give at least one function name');
    if (!idents.length) throw new Error('idents: give at least one identifier');
    const ID = oneOf(idents), PREo = opt(oneOf(PRE)), OP = oneOf(OPS.map((o) => ` ${o} `));
    const leaves = [ID, oneOf(KW)]; if (strings.length) leaves.push(oneOf(strings.map(quote)));
    const iAtoms = [seq([oneOf([...idents, 'this']), opt(seq([lit('.'), ID]))]), oneOf(KW.filter((w) => w !== 'this'))];
    if (strings.length) iAtoms.push(oneOf(strings.map(quote)));
    if (numbers.length) iAtoms.push(oneOf(numbers));
    const iterm = seq([PREo, alt(iAtoms)]);
    const inner = seq([iterm, rep(seq([OP, iterm]), 0, B.inner - 1)]);
    const keys = [ID]; if (strings.length) keys.push(oneOf(strings.map(quote))); if (numbers.length) keys.push(oneOf(numbers));
    const suffix = alt([seq([lit('.'), ID]), seq([lit('('), opt(seq([iterm, rep(seq([lit(', '), iterm]), 0, B.args - 1)])), lit(')')]), seq([lit('['), alt(keys), lit(']')])]);
    const atom = alt([...leaves, seq([lit('('), inner, lit(')')])]);
    const heads = [seq([atom, rep(suffix, 0, B.suffixes)])]; if (numbers.length) heads.push(oneOf(numbers));
    const term = seq([PREo, alt(heads)]);
    const expr = seq([term, rep(seq([OP, term]), 0, B.terms - 1)]);
    return { ir: seq([lit('function '), oneOf(names), lit('('), opt(seq([ID, rep(seq([lit(', '), ID]), 0, B.params - 1)])), lit(') {\n  return '), expr, lit(';\n}')]) };
  } catch (e) { return { error: String(e && e.message || e) }; }
}
